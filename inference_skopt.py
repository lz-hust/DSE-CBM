import torch
import os
import yaml
import argparse
from pathlib import Path
import torchaudio
import torchaudio.transforms as T
from tabulate import tabulate
import pandas as pd
import hashlib
from pyannote.database import registry, FileFinder
from pyannote.audio import Model
from pyannote.audio.pipelines import SpeakerDiarization as SpeakerDiarizationPipeline
from pyannote.audio.pipelines.utils.getter import get_model
from pyannote.metrics.diarization import DiarizationErrorRate
from skopt import gp_minimize
from skopt.space import Integer, Real
from skopt.plots import plot_convergence
import matplotlib.pyplot as plt

class SegmentationWrapper(Model):
    def __init__(self, original_model):
        super().__init__()
        self.task = original_model.task
        self.original_model = original_model
        self.receptive_field = original_model.receptive_field
        self.specifications = original_model.specifications
        self._threshold = getattr(original_model, 'threshold', 0.5)
        self._min_duration_off = getattr(original_model, 'min_duration_off', 0.0)

    @property
    def threshold(self):
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        self._threshold = value

    @property
    def min_duration_off(self):
        return self._min_duration_off

    @min_duration_off.setter
    def min_duration_off(self, value):
        self._min_duration_off = value

    def forward(self, waveform: torch.Tensor, **kwargs):
        logits, _ = self.original_model(waveform,** kwargs)
        return logits

    def num_frames(self, num_samples: int, sample_rate: int = 16000) -> int:
        return self.original_model.num_frames(num_samples, sample_rate)

    @property
    def dimension(self) -> int:
        return self.original_model.dimension

    @property
    def classes(self) -> int:
        return self.original_model.classes


def get_free_gpu():
    return 0


def parse_arguments():
    parser = argparse.ArgumentParser(description='Test speaker diarization model with skopt hyperparameter optimization')
    parser.add_argument('--path', type=str, required=True, help='Path to the directory containing the trained model for testing.')
    parser.add_argument('--n_calls', type=int, default=100, help='Number of evaluations for hyperparameter optimization.')
    parser.add_argument('--random_state', type=int, default=3407, help='Random seed for reproducibility.')
    args = parser.parse_args()
    return Path(args.path), args.n_calls, args.random_state

def load_config(train_dir):
    config_path = os.path.join(train_dir, "config.yaml")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def setup_protocol(config):
    protocol_name = config["choice"]
    db_yaml_path = ""
    for key, proto in config["protocol_name"].items():
        if proto == protocol_name:
            db_yaml_path = config["db_yaml_path"].get(key)
            break
    if not db_yaml_path:
        raise ValueError(f"No database configuration matching '{protocol_name}' found")
    registry.load_database(db_yaml_path)
    return registry.get_protocol(protocol_name, preprocessors={"audio": FileFinder()})

def get_pipeline_params(config, min_cluster_size, threshold):
    min_cluster_size = int(min_cluster_size) 
    threshold = round(float(threshold), 6)  
    predefined = {
        "AISHELL4.SpeakerDiarization.Custom": {
            "clustering": {"method": "centroid", "min_cluster_size": 18, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.49}
        },
        "AliMeeting.SpeakerDiarization.Original": {
            "clustering": {"method": "centroid", "min_cluster_size": 20, "threshold": 0.62},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.48}
        },
        "MSDWILD.SpeakerDiarization.CustomFew": {
            "clustering": {"method": "centroid", "min_cluster_size": 18, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.5}
        },
        "ClassRoom.SpeakerDiarization.Original": {
            "clustering": {"method": "centroid", "min_cluster_size": 7, "threshold": 0.7377844966526184},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.5}
        },
        "RAMC.SpeakerDiarization.Full": {
            "clustering": {"method": "centroid", "min_cluster_size": 18, "threshold": 0.62},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.44}
        },
        "VoxConverse.SpeakerDiarization.Custom1": {
            "clustering": {"method": "centroid", "min_cluster_size": 12, "threshold": 0.78},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.48}
        },
        "AMI-SDM.SpeakerDiarization.only_words": {
            "clustering": {"method": "centroid", "min_cluster_size": 18, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.44}
        }
    }
    if config["choice"] in predefined:
        params = predefined[config["choice"]]
        params["clustering"]["min_cluster_size"] = min_cluster_size
        params["clustering"]["threshold"] = threshold
        return params
    else:
        return {
            "clustering": {"method": "centroid", "min_cluster_size": min_cluster_size, "threshold": threshold},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.5}
        }


def preprocess_audio(audio_path, target_sample_rate=16000):
    try:
        waveform, sr = torchaudio.load(audio_path)
        if sr != target_sample_rate:
            resampler = T.Resample(orig_freq=sr, new_freq=target_sample_rate)
            waveform = resampler(waveform)
        if waveform.ndim > 1 and waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if waveform.shape[1] < target_sample_rate:
            raise ValueError(f"Audio too short ({waveform.shape[1]/target_sample_rate:.2f} seconds)")
        return waveform, target_sample_rate
    except Exception as e:
        raise RuntimeError(f"Failed to preprocess audio {audio_path}: {e}")

def run_inference_for_optimization(params, train_dir, protocol, device_id, ckpt_path, test_dir):
    min_cluster_size, threshold = params
    min_cluster_size = int(min_cluster_size)  
    threshold = round(float(threshold), 6)  
    pipeline_params = get_pipeline_params({"choice": protocol.name}, min_cluster_size, threshold)
    
    device = f"cuda:{device_id}" if device_id is not None else "cpu"
    metric = DiarizationErrorRate()
    ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
    save_dir = os.path.join(test_dir, f"{ckpt_name[:12]}_min_cluster_size_{min_cluster_size}_threshold_{threshold:.6f}")
    os.makedirs(save_dir, exist_ok=True)

    try:
        current_model = Model.from_pretrained(ckpt_path, map_location=device, weights_only=True)
        wrapped_model = SegmentationWrapper(current_model).to(device)
        wrapped_model.threshold = pipeline_params["segmentation"]["threshold"]
        wrapped_model.min_duration_off = pipeline_params["segmentation"]["min_duration_off"]

        torch.cuda.empty_cache()
        pipeline = SpeakerDiarizationPipeline(
            segmentation=get_model(wrapped_model),
            embedding="speechbrain/spkrec-ecapa-voxceleb",
            embedding_exclude_overlap=True,
            clustering="AgglomerativeClustering",
            use_auth_token=os.getenv("HF_AUTH_TOKEN")
        )
        pipeline.instantiate(pipeline_params)
        pipeline.to(torch.device(device))

        rttm_dir = os.path.join(save_dir, "rttm")
        os.makedirs(rttm_dir, exist_ok=True)
        # Ensure saved YAML uses Python native types
        pipeline_params_for_yaml = {
            "clustering": {
                "method": pipeline_params["clustering"]["method"],
                "min_cluster_size": int(pipeline_params["clustering"]["min_cluster_size"]),
                "threshold": float(pipeline_params["clustering"]["threshold"])
            },
            "segmentation": {
                "min_duration_off": float(pipeline_params["segmentation"]["min_duration_off"]),
                "threshold": float(pipeline_params["segmentation"]["threshold"])
            }
        }
        with open(os.path.join(save_dir, "params.yaml"), "w") as f:
            yaml.safe_dump(pipeline_params_for_yaml, f, default_flow_style=False)

        test_files = list(getattr(protocol, "test")())
        metric.reset()
        error_log = os.path.join(save_dir, "errors.log")
        for idx, file in enumerate(test_files, 1):
            try:
                reference = file["annotation"]
                uem = file["annotated"]
                waveform, sr = preprocess_audio(file["audio"])
                hypothesis = pipeline({"waveform": waveform, "sample_rate": sr})
                with open(os.path.join(rttm_dir, f"{file['uri']}.rttm"), "w") as rttm:
                    hypothesis.write_rttm(rttm)
                metric(reference, hypothesis, uem=uem)
            except Exception as e:
                with open(error_log, "a") as f:
                    f.write(f"Failed to process file {file['uri']}: {str(e)}\n")
                continue

        report = metric.report(display=False)
        try:
            der = report.loc['TOTAL', ('diarization error rate', '%')]
            if isinstance(der, pd.Series):
                der = der.iloc[0]
        except KeyError:
            possible_der_columns = [('diarization error rate', '%'), ('DER', '%'), ('diarization error rate', '')]
            possible_index = ['TOTAL', 'total']
            for index in possible_index:
                for col in possible_der_columns:
                    if col in report.columns and index in report.index:
                        der = report.loc[index, col]
                        if isinstance(der, pd.Series):
                            der = der.iloc[0]
                        break
                else:
                    continue
                break
            else:
                raise KeyError("Failed to extract DER value from report, please check report structure")

        result_path = os.path.join(save_dir, "result.txt")
        with open(result_path, "w") as f:
            f.write(tabulate(report, headers="keys", tablefmt="grid", showindex=True))
        print(f"Parameter combination: min_cluster_size={min_cluster_size}, threshold={threshold:.6f}, DER: {der:.5f}%")
        return der

    except Exception as e:
        print(f"Error occurred while processing parameter combination min_cluster_size={min_cluster_size}, threshold={threshold:.6f}: {e}")
        with open(os.path.join(test_dir, "global_errors.log"), "a") as f:
            f.write(f"Parameter combination min_cluster_size={min_cluster_size}, threshold={threshold:.6f} failed to process: {str(e)}\n")
        return float('inf') 

def main():
    train_dir, n_calls, random_state = parse_arguments()
    config = load_config(train_dir)
    protocol = setup_protocol(config)
    device_id = get_free_gpu()

    space = [
        Integer(16, 24, name='min_cluster_size'),
        Real(0.57, 0.7, name='threshold')
    ]


    test_dir = os.path.join(train_dir, "test")
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)
    else:
        existing_ids = [
            int(d.split("_")[-1]) for d in os.listdir(train_dir)
            if d.startswith("test_") and d.split("_")[-1].isdigit()
        ]
        next_id = max(existing_ids, default=0) + 1
        test_dir = os.path.join(train_dir, f"test_{next_id}")
        os.makedirs(test_dir)

    checkpoints_dir = os.path.join(train_dir, "checkpoints")
    ckpt_files = [f for f in os.listdir(checkpoints_dir) if f.endswith(".ckpt")]
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoint files found in {checkpoints_dir}")
    print(f"Found {len(ckpt_files)} checkpoints, will optimize sequentially")

    summary_results = []

    for ckpt_file in ckpt_files:
        ckpt_path = os.path.join(checkpoints_dir, ckpt_file)
        print(f"\n===== Optimizing checkpoint: {ckpt_file} =====")

        def objective(params):
            return run_inference_for_optimization(params, train_dir, protocol, device_id, ckpt_path, test_dir)

        result = gp_minimize(
            func=objective,
            dimensions=space,
            n_calls=n_calls,
            n_initial_points=20,  
            random_state=random_state,
            verbose=True
        )

        best_params = {
            "min_cluster_size": int(result.x[0]),  
            "threshold": round(float(result.x[1]), 6), 
            "best_der": float(result.fun)  
        }
        result_path = os.path.join(test_dir, f"{os.path.splitext(ckpt_file)[0]}_optimization_results.yaml")
        with open(result_path, "w") as f:
            yaml.safe_dump(best_params, f, default_flow_style=False)
        print(f"\nCheckpoint {ckpt_file} optimization completed, best parameters: {best_params}")
        print(f"Optimization results saved to: {result_path}")

        summary_results.append({
            "checkpoint": ckpt_file,
            "best_min_cluster_size": best_params["min_cluster_size"],
            "best_threshold": best_params["threshold"],
            "best_der": best_params["best_der"]
        })

        plot_convergence(result)
        plt.savefig(os.path.join(test_dir, f"{os.path.splitext(ckpt_file)[0]}_convergence.png"))
        plt.close()

    summary_df = pd.DataFrame(summary_results)
    summary_df = summary_df.sort_values(by="best_der")  
    summary_path = os.path.join(test_dir, "summary_results.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nOptimization results for all checkpoints summarized and saved to: {summary_path}")

    print(f"\nAll checkpoint optimizations completed, results summarized in: {test_dir}")

if __name__ == "__main__":
    main()
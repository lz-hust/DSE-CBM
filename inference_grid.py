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
    parser = argparse.ArgumentParser(description='Test speaker diarization model with adjustable parameters')
    parser.add_argument('--path', type=str, required=True, help='Path to the directory containing the trained model for testing.')
    parser.add_argument('--min_cluster_size', type=int, default=14, help='Minimum cluster size for clustering.')
    parser.add_argument('--threshold', type=float, default=0.658, help='Threshold for clustering.')
    args = parser.parse_args()
    return Path(args.path), args.min_cluster_size, args.threshold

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
    predefined = {
        "AISHELL4.SpeakerDiarization.Custom": {
            "clustering": {"method": "centroid", "min_cluster_size": 19, "threshold": 0.67},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.48}
        },
        "AliMeeting.SpeakerDiarization.Original": {
            "clustering": {"method": "centroid", "min_cluster_size": 20, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.48}
        },
        "MSDWILD.SpeakerDiarization.CustomFew": {
            "clustering": {"method": "centroid", "min_cluster_size": 20, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.48}
        },
        "ClassRoom.SpeakerDiarization.Original": {
            "clustering": {"method": "centroid", "min_cluster_size": 7, "threshold": 0.7377844966526184},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.5}
        },
        "RAMC.SpeakerDiarization.Full": {
            "clustering": {"method": "centroid", "min_cluster_size": 20, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.42}
        },
        "VoxConverse.SpeakerDiarization.Custom1": {
            "clustering": {"method": "centroid", "min_cluster_size": min_cluster_size, "threshold": threshold},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.56}
        },
        "AMI-SDM.SpeakerDiarization.only_words": {
            "clustering": {"method": "centroid", "min_cluster_size": 20, "threshold": 0.6},
            "segmentation": {"min_duration_off": 0.0, "threshold": 0.42}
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

def run_inference(train_dir, protocol, pipeline_params, device_id):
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
    
    device = f"cuda:{device_id}" if device_id is not None else "cpu"
    print(f"Using device: {device}")

    metric = DiarizationErrorRate()
    checkpoints_dir = os.path.join(train_dir, "checkpoints")
    ckpt_files = [f for f in os.listdir(checkpoints_dir) if f.endswith(".ckpt")]
    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoint files found in {checkpoints_dir}")
    print(f"Found {len(ckpt_files)} checkpoints, will test them sequentially")

    for ckpt_file in ckpt_files:
        ckpt_path = os.path.join(checkpoints_dir, ckpt_file)
        ckpt_name = os.path.splitext(ckpt_file)[0]
        save_dir = os.path.join(test_dir, ckpt_name[:12])
        os.makedirs(save_dir, exist_ok=True)
        print(f"\n===== Testing checkpoint: {ckpt_file} =====")
        print(f"Current parameters: min_cluster_size={pipeline_params['clustering']['min_cluster_size']}, threshold={pipeline_params['clustering']['threshold']}")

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
            with open(os.path.join(save_dir, "params.yaml"), "w") as f:
                yaml.dump(pipeline_params, f, default_flow_style=False)

            test_files = list(getattr(protocol, "test")())
            print(f"Found {len(test_files)} test files, starting processing...")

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
                    print(f"[{idx}/{len(test_files)}] Processing completed: {file['uri']}")

                except Exception as e:
                    print(f"[{idx}/{len(test_files)}] Processing failed: {file['uri']} (Error: {e})")
                    with open(error_log, "a") as f:
                        f.write(f"File {file['uri']} processing failed: {str(e)}\n")
                    continue

            report = metric.report(display=False)
            result_path = os.path.join(save_dir, "result.txt")
            with open(result_path, "w") as f:
                f.write(tabulate(report, headers="keys", tablefmt="grid", showindex=True))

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

            print(f"Checkpoint {ckpt_file} evaluation completed, DER: {der:.2f}%")
            print(f"Detailed report saved to: {result_path}")

        except Exception as e:
            print(f"Error occurred while processing checkpoint {ckpt_file}: {e}, will skip this checkpoint")
            with open(os.path.join(test_dir, "global_errors.log"), "a") as f:
                f.write(f"Checkpoint {ckpt_file} processing failed: {str(e)}\n")
            continue

    print(f"\nAll checkpoints tested, results summarized in: {test_dir}")


def main():
    train_dir, min_cluster_size, threshold = parse_arguments()
    config = load_config(train_dir)
    protocol = setup_protocol(config)
    pipeline_params = get_pipeline_params(config, min_cluster_size, threshold)
    device_id = get_free_gpu()
    run_inference(train_dir, protocol, pipeline_params, device_id)

if __name__ == "__main__":
    main()
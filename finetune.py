import os
import sys
import yaml
import argparse
from pyannote.database import registry, FileFinder
from pyannote.audio.tasks.segmentation.speaker_diarization import SpeakerDiarization
from bet_pipeline.speaker_diarization_bet import SpeakerDiarization_bet
from model.sd_model.lwfa3_conbimamba import LWFA3_conbimamba
from model.sd_model.lwfa5_conbimamba import LWFA5_conbimamba
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
import numpy as np
import random
import pytorch_lightning as pl
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR, ReduceLROnPlateau
from optim.c_adamw import C_AdamW

def linear_warmup_lambda(warmup_epochs):
    def lr_lambda(current_epoch):
        return min(1.0, current_epoch / max(1, warmup_epochs))
    return lr_lambda

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    print(f"seed set: {seed}")

def parse_arguments():
    parser = argparse.ArgumentParser(description='Finetune the model with specified dataset.')
    parser.add_argument('--dataset', type=str, required=True, choices=['ali', 'aishell', 'msd', 'class', 'ramc', 'ami', 'voxconverse', 'mini', 'simu'], help='The dataset to use for finetuning.')
    parser.add_argument('--wav', type=str, required=True, choices=['WAV2VEC2_BASE', 'WAVLM_BASE', 'WAVLM_LARGE', 'WAVLM_BASE_PLUS', 'HUBERT_BASE', 'MFCC', 'FBANK'], help='wav2vec choice.')
    parser.add_argument('--fusion', type=str, required=True, choices=['kan', 'Adaptive', 'Fusion', 'First', 'Last'], help='Fusion method choice.')
    parser.add_argument('--duration', type=float, required=True, choices=[10.0, 20.0, 30.0], help='Handle time duration.')
    parser.add_argument('--block', type=str, default="LWFA3_conbimamba", choices=["LWFA5_conbimamba", "LWFA3_conbimamba"], help='Block choice.')
    parser.add_argument('--pretrained_ckpt', type=str, required=True, help='Path to pretrained checkpoint (.ckpt).')
    args = parser.parse_args()
    fusion_method = {'kan': -2, 'Adaptive': -1, 'Fusion': 0, 'First': 1, 'Last': 2}.get(args.fusion, 2)
    wav2vec_config = {"wav2vec": args.wav, "fusion": fusion_method}
    return args.dataset, wav2vec_config, args.duration, args.block, args.pretrained_ckpt

def load_configuration(duration):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    with open('model_config.yaml', 'r') as file:
        blocks_architecture = yaml.safe_load(file)
    config_path = f"finetune_loss_{duration}.yaml"
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return blocks_architecture, config

def setup_database(dataset_name, config):
    dataset_map = {
        'ali': ("alimeeting", "alimeeting"),
        'aishell': ("aishell4", "aishell4"),
        'msd': ("msdwild", "msdwild"),
        'class': ("classroom", "classroom"),
        'ramc': ("ramc", "ramc"),
        'ami': ("ami", "ami"),
        'voxconverse': ("voxconverse", "voxconverse"),
        'mini':("mini","mini"),
        'simu': ("simu", "simu")
    }
    if dataset_name not in dataset_map:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    db_key, proto_key = dataset_map[dataset_name]
    DB_YAML_PATH = config["db_yaml_path"][db_key]
    PROTOCOL_NAME = config["protocol_name"][proto_key]
    config["choice"] = PROTOCOL_NAME
    registry.load_database(DB_YAML_PATH)
    protocol = registry.get_protocol(PROTOCOL_NAME, preprocessors={"audio": FileFinder()})
    return protocol

def create_task(protocol, config):
    task = SpeakerDiarization_bet(
        **config["speaker_diarization_task"],
        protocol=protocol,
        cache=f'{config["choice"]}.protocol.cache'
    )
    print(f"Warm-up: {task.warm_up}")
    print(f"Pin Memory: {task.pin_memory}")
    print(f"VAD Loss: {task.vad_loss}")
    print(f"Max Speakers per Chunk: {task.max_speakers_per_chunk}")
    print(f"Max Speakers per Frame: {task.max_speakers_per_frame}")
    print(f"Change weight: {task.change_weight}")
    print(f"Batch Size: {task.batch_size}")
    task.setup() 
    return task

def create_model(task, blocks_architecture, wav2vec_config, block, pretrained_ckpt):
    if not os.path.exists(pretrained_ckpt):
        raise FileNotFoundError(f"Pretrained checkpoint does not exist: {pretrained_ckpt}")
    checkpoint = torch.load(pretrained_ckpt, map_location='cpu')
    print("Checkpoint state_dict keys:", list(checkpoint['state_dict'].keys())[:10])
    
    hparams = checkpoint.get('hyper_parameters', {})
    ckpt_block = hparams.get('block', None)
    ckpt_wav = hparams.get('wav', None)
    ckpt_fusion = hparams.get('fusion', None)
    
    if not (ckpt_block and ckpt_wav and ckpt_fusion):
        print("Warning: Checkpoint does not contain complete hparams, please manually confirm that --block, --wav, --fusion match the pretraining configuration!")
    else:
        if ckpt_block != block:
            print(f"Warning: Block mismatch, checkpoint uses {ckpt_block}, command line provides {block}")
        if ckpt_wav != wav2vec_config['wav2vec']:
            print(f"Warning: Wav mismatch, checkpoint uses {ckpt_wav}, command line provides {wav2vec_config['wav2vec']}")
        if ckpt_fusion != {v: k for k, v in {'kan': -2, 'Adaptive': -1, 'Fusion': 0, 'First': 1, 'Last': 2}.items()}.get(wav2vec_config['fusion'], 'unknown'):
            print(f"Warning: Fusion mismatch, checkpoint uses {ckpt_fusion}, command line provides {wav2vec_config['fusion']}")


    if block == "LWFA3_conbimamba":
        sd_model = LWFA3_conbimamba(
            wav2vec=wav2vec_config["wav2vec"],
            wav2vec_layer=wav2vec_config["fusion"],
            conbimamba=blocks_architecture.get("multi_scale_conbimamba", {}),
            linear={"hidden_size": 128, "num_layers": 2},
            task=task,
        )
    elif block == "LWFA5_conbimamba":
        sd_model = LWFA5_conbimamba(
            wav2vec=wav2vec_config["wav2vec"],
            wav2vec_layer=wav2vec_config["fusion"],
            conbimamba=blocks_architecture.get("multi_scale_conbimamba", {}),
            linear={"hidden_size": 128, "num_layers": 2},
            task=task,
        )

    sd_model.build()
    
    try:
        sd_model.load_state_dict(checkpoint['state_dict'], strict=True)
        print(f"Successfully loaded pretrained checkpoint strictly: {pretrained_ckpt}")
    except RuntimeError as e:
        print(f"Strict loading failed: {e}")
        print("Attempting non-strict loading...")
        state_dict = checkpoint['state_dict']
        model_dict = sd_model.state_dict()
        filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict}
        model_dict.update(filtered_dict)
        sd_model.load_state_dict(model_dict)
        print(f"Non-strictly loaded pretrained checkpoint: {pretrained_ckpt}")
        print("Ignored keys:", [k for k in state_dict if k not in model_dict])
    
    print(f"Checkpoint hparams: block={ckpt_block}, wav={ckpt_wav}, fusion={ckpt_fusion}")
    return sd_model

def setup_logging(config, dataset_name):
    project_path = os.path.dirname(os.path.abspath(__file__))
    logger = TensorBoardLogger(save_dir=project_path, name=f"finetune_{dataset_name}_logs")
    os.makedirs(logger.log_dir, exist_ok=True)
    with open(os.path.join(logger.log_dir, "config.yaml"), "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    return logger

def train_model(mamba_diar, logger, config, dataset_name):
    checkpoint_callback = ModelCheckpoint(
        monitor="DiarizationErrorRate",
        mode="min",
        save_top_k=1,
        filename=f"finetune-loss-best-{{epoch}}-{{DiarizationErrorRate:.3f}}",
    )
    last_model_checkpoint = ModelCheckpoint(
        every_n_epochs=1,
        save_top_k=3,
        filename=f"finetune-loss-last-{{epoch}}-{{DiarizationErrorRate:.3f}}",
    )
    early_stopping_callback = EarlyStopping(
        monitor="DiarizationErrorRate",
        mode="min",
        patience=config.get("finetune_patience", 5),
        verbose=True,
    )
    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    optimizer_cfg = config.get("finetune_optimizer", {})
    optimizer_name = optimizer_cfg.get("name", "Adam")
    optim_kwargs = {k: v for k, v in optimizer_cfg.items() if k != "name"}
    if optimizer_name == "C_AdamW":
        optimizer = C_AdamW(mamba_diar.parameters(), **optim_kwargs)
    else:
        optim_cls = getattr(torch.optim, optimizer_name, torch.optim.Adam)
        optimizer = optim_cls(mamba_diar.parameters(), **optim_kwargs)

    scheduler_cfg = config.get("finetune_scheduler", {})
    scheduler_name = scheduler_cfg.get("name", None)
    scheduler_kwargs = {k: v for k, v in scheduler_cfg.items() if k not in ["name", "warmup_epochs"]}

    if scheduler_name == "WarmupCosine":
        warmup_epochs = scheduler_cfg.get("warmup_epochs", 0)
        max_epochs = scheduler_cfg.get("max_epochs", config["finetune_trainer"]["max_epochs"])
        min_lr = scheduler_cfg.get("min_lr", 0.0)
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max_epochs - warmup_epochs,
            eta_min=min_lr
        )
        if warmup_epochs > 0:
            warmup_scheduler = LambdaLR(optimizer, lr_lambda=linear_warmup_lambda(warmup_epochs))
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs]
            )
        else:
            scheduler = cosine_scheduler
        lr_scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "monitor": "DiarizationErrorRate",
            "frequency": 1,
        }
        optimizers = {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    elif scheduler_name == "CosineAnnealingLR":
        warmup_epochs = scheduler_cfg.get("warmup_epochs", 0)
        max_epochs = config["finetune_trainer"]["max_epochs"]
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max_epochs - warmup_epochs,
            **scheduler_kwargs
        )
        if warmup_epochs > 0:
            warmup_scheduler = LambdaLR(optimizer, lr_lambda=linear_warmup_lambda(warmup_epochs))
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[warmup_epochs]
            )
        else:
            scheduler = cosine_scheduler
        lr_scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "monitor": "DiarizationErrorRate",
            "frequency": 1,
        }
        optimizers = {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

    elif scheduler_name == "ReduceLROnPlateau":
        warmup_epochs = scheduler_cfg.get("warmup_epochs", 0)
        plateau_scheduler = ReduceLROnPlateau(
            optimizer, **scheduler_kwargs
        )
        warmup_scheduler = None
        if warmup_epochs > 0:
            class WarmupReduceLROnPlateau:
                def __init__(self, warmup_scheduler, plateau_scheduler, warmup_epochs, optimizer):
                    self.warmup_scheduler = warmup_scheduler
                    self.plateau_scheduler = plateau_scheduler
                    self.warmup_epochs = warmup_epochs
                    self.current_epoch = 0
                    self.optimizer = optimizer
                    self.base_lrs = [group['lr'] for group in optimizer.param_groups]
                    self.last_valid_metric = None
                    self.is_sanity_check = True

                def step(self, metrics=None):
                    if metrics is not None:
                        try:
                            if isinstance(metrics, torch.Tensor):
                                metrics = metrics.item()
                            self.last_valid_metric = float(metrics)
                            print(f"[Metric Cache] Cached DiarizationErrorRate: {self.last_valid_metric}")
                        except (TypeError, ValueError):
                            print(f"[Warning] Invalid metric value: {metrics}")
                    if self.is_sanity_check:
                        print("[Debug] Skipping scheduler update during sanity check phase")
                        return
                    self.current_epoch += 1
                    if self.current_epoch <= self.warmup_epochs:
                        self.warmup_scheduler.step()
                        print(f"[Warmup] Epoch {self.current_epoch}, Learning rate: {[group['lr'] for group in self.optimizer.param_groups]}")
                    else:
                        if self.last_valid_metric is None:
                            raise ValueError(f"No valid metric for Plateau phase (epoch {self.current_epoch})!")
                        self.plateau_scheduler.step(self.last_valid_metric)
                        print(f"[Plateau] Epoch {self.current_epoch}, Learning rate: {[group['lr'] for group in self.optimizer.param_groups]}")
                def state_dict(self):
                    return {
                        "warmup_scheduler": self.warmup_scheduler.state_dict(),
                        "plateau_scheduler": self.plateau_scheduler.state_dict(),
                        "current_epoch": self.current_epoch,
                        "base_lrs": self.base_lrs,
                        "last_valid_metric": self.last_valid_metric
                    }

                def load_state_dict(self, state_dict):
                    self.warmup_scheduler.load_state_dict(state_dict["warmup_scheduler"])
                    self.plateau_scheduler.load_state_dict(state_dict["plateau_scheduler"])
                    self.current_epoch = state_dict["current_epoch"]
                    self.base_lrs = state_dict["base_lrs"]
                    self.last_valid_metric = state_dict["last_valid_metric"]

                @property
                def param_groups(self):
                    return self.optimizer.param_groups

                def set_sanity_check(self, is_sanity):
                    self.is_sanity_check = is_sanity

            warmup_scheduler = LambdaLR(optimizer, lr_lambda=linear_warmup_lambda(warmup_epochs))
            scheduler = WarmupReduceLROnPlateau(
                warmup_scheduler, 
                plateau_scheduler, 
                warmup_epochs,
                optimizer
            )
            def lr_scheduler_step(self, scheduler, metric):
                pass
            mamba_diar.lr_scheduler_step = lr_scheduler_step.__get__(mamba_diar, type(mamba_diar))

            def on_validation_epoch_end(self):
                if hasattr(super(type(self), self), 'on_validation_epoch_end'):
                    super(type(self), self).on_validation_epoch_end()
                der = self.trainer.callback_metrics.get("DiarizationErrorRate")
                if der is None:
                    print("Warning: DiarizationErrorRate not found after validation")
                    return
                scheduler = self.lr_schedulers()
                if isinstance(scheduler, WarmupReduceLROnPlateau):
                    is_sanity_check = self.trainer.sanity_checking
                    scheduler.set_sanity_check(is_sanity_check)
                    if not is_sanity_check:
                        print(f"[Post-validation Update] Updating scheduler with DiarizationErrorRate={der}")
                        scheduler.step(der)
            mamba_diar.on_validation_epoch_end = on_validation_epoch_end.__get__(mamba_diar, type(mamba_diar))
        else:
            scheduler = plateau_scheduler
            def on_validation_epoch_end(self):
                if hasattr(super(type(self), self), 'on_validation_epoch_end'):
                    super(type(self), self).on_validation_epoch_end()
                der = self.trainer.callback_metrics.get("DiarizationErrorRate")
                if der is not None:
                    self.lr_schedulers().step(der)
            mamba_diar.on_validation_epoch_end = on_validation_epoch_end.__get__(mamba_diar, type(mamba_diar))

        lr_scheduler_config = {
            "scheduler": scheduler,
            "interval": "epoch",
            "monitor": "DiarizationErrorRate",
            "frequency": 1,
            "strict": False
        }
        optimizers = {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}
    else:
        print(f"⚠️ Unrecognized scheduler name: {scheduler_name}, will use optimizer only")
        optimizers = {"optimizer": optimizer}
    print("Configured optimizer parameters:", optim_kwargs)
    print("Configured scheduler parameters:", scheduler_kwargs)
    print("Optimizer configuration:", optimizers)

    mamba_diar.configure_optimizers = lambda: optimizers

    trainer = Trainer(
        callbacks=[checkpoint_callback, last_model_checkpoint, early_stopping_callback, lr_monitor],
        **config["finetune_trainer"],
        logger=logger
    )
    trainer.fit(mamba_diar)

if __name__ == "__main__":
    dataset_name, wav2vec_config, duration, block, pretrained_ckpt = parse_arguments()
    blocks_architecture, config = load_configuration(duration)
    protocol = setup_database(dataset_name, config)
    set_seed(config.get("seed", 3407))
    task = create_task(protocol, config)
    sd_model = create_model(task, blocks_architecture, wav2vec_config, block, pretrained_ckpt)
    logger = setup_logging(config, dataset_name)
    train_model(sd_model, logger, config, dataset_name)
# Adapted from the UltraVox repository (MIT License)
# Original source: https://github.com/fixie-ai/ultravox/training/config_base.py

import dataclasses
import datetime
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import simple_parsing
import torch

from data import datasets
from data import types
from model import config as speech_llm_config
from utils import device_helpers


@dataclasses.dataclass
class DatasetOptions:
    name: str
    weight: float = 1.0
    include_audio: bool = True
    audio_root: Optional[str] = None


@dataclasses.dataclass
class TrainConfig:
    # ---------------------------------------------------------------------------
    # Model parameters
    # ---------------------------------------------------------------------------
    # Text and audio models
    text_model: str
    audio_model: str | None
    # Model type: "speech_llm"
    model_type: str = simple_parsing.choice("speech_llm", default="speech_llm")
    # Path to load model checkpoint (local/HF/W&B)
    model_load_dir: Optional[str] = None
    # Chat template string or path to file containing chat template (starts with "file:")
    chat_template: Optional[str] = None
    # Loss mask type
    loss_mask_type: speech_llm_config.LossMaskType = (
        speech_llm_config.LossMaskType.LAST_ASSISTANT
    )
    # List of parameter name patterns to selectively load from the checkpoint
    # If None, all parameters will be loaded. If specified, only parameters
    # whose names match one of the patterns in the list will be loaded.
    # Patterns are Unix shell-style wildcards (e.g. "text_tower.*", "*.weight")
    model_load_parameters: Optional[List[str]] = None
    # If True, the optimizer and scheduler states are also loaded from model_load_dir
    # and training is resumed. o/w only the model weights are loaded if present.
    resume_from_load_dir: bool = False
    # If True, we don't initalize the audio projector.
    llm_only_training: bool = False
    # When resuming from a checkpoint, we can skip the same number of samples as in the previous run.
    # If False, this makes sure that we get the same data loading as if we had not interrupted the training.
    # If True, this allows the training to begin faster (as that skipping step can take a long time). In this case,
    # it's recommended to change the train dataset seed, which train.py will do automatically.
    ignore_data_skip: bool = True

    # LoRA configs
    text_model_lora_config: Optional[speech_llm_config.LoraConfigSimplified] = None
    audio_model_lora_config: Optional[speech_llm_config.LoraConfigSimplified] = None

    # ---------------------------------------------------------------------------
    # Model parameters
    # ---------------------------------------------------------------------------
    projector_ln_mid: bool = True
    # Disable layerdrop
    disable_layerdrop: bool = False
    # Audio latency block size (e.g., 100 for 1s, etc.)
    audio_latency_block_size: Optional[int] = None

    # Context adapter (optional; default off)
    use_context_adapter: bool = False
    context_adapter_num_heads: int = 4
    context_adapter_num_slots: int = 8
    context_adapter_conv_kernel: int = 3
    context_adapter_conv_dropout: float = 0.1
    context_adapter_attn_dropout: float = 0.2

    # ---------------------------------------------------------------------------
    # Dataset parameters
    # ---------------------------------------------------------------------------
    # Datasets as dicts (converted to list of DatasetConfig later)
    data_sets: List[Dict[str, Any]] = simple_parsing.list_field()
    # Train/Val/Eval sets as dicts (converted to list of DatasetOptions later)
    train_sets: List[Dict[str, Any]] = simple_parsing.list_field()
    val_sets: List[Dict[str, Any]] = simple_parsing.list_field()
    eval_sets: List[Dict[str, Any]] = simple_parsing.list_field()

    # Dataset args
    # Dataset args
    train_dataset_args: types.TrainDatasetArgs = simple_parsing.field(
        default_factory=types.TrainDatasetArgs
    )
    val_dataset_args: types.ValDatasetArgs = simple_parsing.field(
        default_factory=types.ValDatasetArgs
    )
    eval_dataset_args: types.EvalDatasetArgs = simple_parsing.field(
        default_factory=types.EvalDatasetArgs
    )
    # Optional global system prompt template (most datasets override this)
    system_prompt_template: Optional[str] = None

    # ---------------------------------------------------------------------------
    # Experiment and output parameters
    # ---------------------------------------------------------------------------
    exp_name: Optional[str] = None
    output_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None

    # Run modes
    do_train: bool = True
    do_eval: bool = True

    # Dataloader workers
    num_workers: int = 8 if torch.cuda.is_available() else 1
    # assistant response is truncated to avoid OOM errors
    max_response_tokens: Optional[int] = 50
    dataloader_drop_last: bool = False

    # Device and dtype
    device: str = "cuda"
    # The data_type is for model weights only. Does not influence optimizer weights or enable mixed_precision training
    data_type: str = "bfloat16"
    # This is for training. Will be passed to the TrainingArguments of the Huggingface Trainer
    bf16_training: bool = False
    fp16_training: bool = False
    # Seed for reproducibility
    seed: int = 42
    # If True, ensures reproducibility on GPU (sets cudnn.deterministic=True, etc.)
    full_determinism: bool = False

    # ---------------------------------------------------------------------------
    # Training parameters
    # ---------------------------------------------------------------------------
    # Batch/step settings
    batch_size: int = 4
    val_batch_size: int = 8
    grad_accum_steps: int = 1
    num_epochs: int = 1
    max_steps: int = 0  # overrides num_epochs if > 0

    use_dynamic_batch: bool = False
    dynamic_batch_seq_length: int = 40000
    dynamic_batch_input_name: str = "audio"

    # Optimizer and scheduler
    optimizer: str = "adamw_torch"
    lr: float = 1e-5
    lr_scheduler: str = "cosine"  # options: linear, cosine, cosine_with_restarts, etc.
    lr_scheduler_kwargs: Dict[str, Any] = simple_parsing.field(default_factory=dict)
    lr_warmup_steps: int = 0
    weight_decay: float = 0.0

    # Loss config
    loss_config: Optional[speech_llm_config.LossConfig] = None
    # Apply custom (KL/Hybrid) loss during evaluation instead of CE-only
    apply_custom_loss_during_eval: bool = False

    # ---------------------------------------------------------------------------
    # Validation, saving, and logging
    # ---------------------------------------------------------------------------
    # If val_steps < 1, treated as fraction of total steps
    val_steps: Optional[float] = None
    val_accum_steps: int = 1
    # If save_steps < 1, treated as fraction of total steps
    save_steps: float = 0
    # Log steps
    logging_steps: int = 1

    # Logging destinations: tensorboard, wandb, etc.
    report_logs_to: List[str] = simple_parsing.list_field("tensorboard")
    # Tags for wandb
    run_tags: List[str] = simple_parsing.list_field()

    verbose: bool = False

    # Augmentations
    train_augmentations: List[Dict[str, Any]] = simple_parsing.list_field()
    eval_augmentations: List[Dict[str, Any]] = simple_parsing.list_field()

    # ---------------------------------------------------------------------------
    # Evaluation parameters
    # ---------------------------------------------------------------------------
    eval_batch_size: int = 4
    eval_max_tokens: int = 512
    eval_temperature: float = 0.0

    # ---------------------------------------------------------------------------
    # Methods to convert dataset configs
    # ---------------------------------------------------------------------------
    def get_data_sets(self) -> List[types.DatasetConfig]:
        return [types.DatasetConfig.from_dict(ds) for ds in self.data_sets]

    def get_train_sets(self) -> List[types.DatasetOptions]:
        return [types.DatasetOptions(**ds) for ds in self.train_sets]

    def get_val_sets(self) -> List[types.DatasetOptions]:
        return [types.DatasetOptions(**ds) for ds in self.val_sets]

    def get_eval_sets(self) -> List[types.DatasetOptions]:
        return [types.DatasetOptions(**ds) for ds in self.eval_sets]


    def __post_init__(self):
        assert self.data_type in ["bfloat16", "float16", "float32"]

        assert not (self.bf16_training and self.fp16_training)

        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        if self.device != "cuda":
            if self.data_type == "bfloat16":
                self.data_type = "float32"
            if self.optimizer == "adamw_bnb_8bit":
                logging.warning(
                    "Using CPU with adamw_bnb_8bit is not supported. Switching to adamw_torch"
                )
                self.optimizer = "adamw_torch"

        if self.exp_name is None:
            self.exp_name = datetime.datetime.now().strftime("exp--%Y-%m-%d--%H-%M-%S")

        if self.output_dir is None:
            self.output_dir = Path("runs") / self.exp_name

        if self.resume_from_load_dir:
            assert bool(
                self.model_load_dir
            ), "model_load_dir must be set if resume_from_load_dir is True"

        # HF Pipeline gets tripped up if the path has a "." in it
        self.output_dir = Path(str(self.output_dir).replace(".", "--"))

        if self.logs_dir is None:
            self.logs_dir = self.output_dir / "logs"

        world_size = device_helpers.get_world_size()



        if self.val_steps:
            if (
                self.val_dataset_args.max_samples == -1
                or self.val_dataset_args.max_samples
                % (world_size * self.val_batch_size)
                != 0
            ):
                raise ValueError(
                    f"val_dataset_args.max_samples must be divisible by the product of world_size and batch_size. "
                    f"Got max_samples={self.val_dataset_args.max_samples}, world_size={world_size}, "
                    f"batch_size={self.val_batch_size}"
                )

        if self.num_workers > 8:
            logging.warning(
                f"num_workers {self.num_workers} is greater than the n_shards of some datasets and can cause issues with the __iter__ method of Range and Interleave datasets. Forcing num_workers to 8 as a temporary fix."
            )
            self.num_workers = 8

        if self.chat_template and self.chat_template.startswith("file://"):
            file_path = self.chat_template[7:].strip()  # Remove "file://" prefix
            try:
                with open(file_path, "r") as f:
                    self.chat_template = f.read()
            except Exception as e:
                raise ValueError(
                    f"Failed to load chat template from file {file_path}: {e}"
                )


def fix_hyphens(arg: str):
    return re.sub(r"^--([^=]+)", lambda m: "--" + m.group(1).replace("-", "_"), arg)


def get_train_config(
    override_sys_args: Optional[List[str]] = None, config_file="meta_config.yaml"
) -> TrainConfig:
    """
    Parse the command line arguments and return a TrainConfig object.

    Args:
        override_sys_args: The command line arguments. If None, sys.argv[1:] is used.
            This is mainly useful for testing.
    """
    args = sys.argv[1:] if override_sys_args is None else override_sys_args

    return simple_parsing.parse(
        config_class=TrainConfig,
        add_config_path_arg=True,
        args=[fix_hyphens(arg) for arg in args],
    )

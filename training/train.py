# Adapted from the UltraVox repository (MIT License)
# Original source: https://github.com/fixie-ai/ultravox/training/train.py

import contextlib
import dataclasses
import datetime
import logging
import os
import random
import traceback
from typing import Dict, List

import datasets as hf_datasets
import torch

import transformers
import wandb
import wandb.sdk

import data as datasets
from model.gated_feature_fusion import GatedFeatureFusion
from training import config_base
from training import model_types
from training import trainer
from evaluation import eval as evaluation_module
from inference import model_inference
from inference import infer
from utils import device_helpers



class GateStatsCallback(transformers.TrainerCallback):
    """Logs mean/std of gate Z from GatedFeatureFusion modules to W&B.

    Simplicity-first: logs averaged metrics across all matching modules.
    """

    def __init__(self, model: torch.nn.Module, prefix_train: str = "train/gff", prefix_eval: str = "eval/gff"):
        self.model = model
        self.prefix_train = prefix_train
        self.prefix_eval = prefix_eval

    @staticmethod
    def _find_gff_modules(model: torch.nn.Module):
        for m in model.modules():
            if isinstance(m, GatedFeatureFusion):
                yield m

    @staticmethod
    def _aggregate_stats(modules) -> dict:
        z_means = []
        z_stds = []
        for m in modules:
            # Access attributes set by the fusion module
            z_means.append(getattr(m, "z_mean_batch", 0.0))
            z_stds.append(getattr(m, "z_std_batch", 0.0))
        if not z_means:
            return {}
        mean_avg = float(sum(z_means) / len(z_means))
        std_avg = float(sum(z_stds) / len(z_stds))
        return {"z_mean": mean_avg, "z_std": std_avg}

    def _log(self, state: transformers.TrainerState, prefix: str):

        if wandb.run is None:
            return
        stats = self._aggregate_stats(list(self._find_gff_modules(self.model)))
        if not stats:
            return
        payload = {f"{prefix}_z_mean": stats["z_mean"], f"{prefix}_z_std": stats["z_std"]}
        # Align step with HF Trainer's global step
        wandb.run.log(payload, step=state.global_step)

    def on_log(self, args, state, control, **kwargs):
        self._log(state, self.prefix_train)

    def on_evaluate(self, args, state, control, **kwargs):
        self._log(state, self.prefix_eval)


def prepare_dataset(
    train_args: config_base.TrainConfig,
    model_pack: model_types.ModelPack,
    data_opts: List[datasets.DatasetOptions],
    data_args: datasets.VoiceDatasetArgs,
    verbose: bool = False,
) -> datasets.SizedIterableDataset:
    data_names = [ds.name for ds in data_opts]
    data_weights = [ds.weight for ds in data_opts]
    data_sets = [
        datasets.create_dataset(
            ds.name,
            data_args,
            audio_root=ds.audio_root,
            verbose=verbose,
        )
        for ds in data_opts
    ]
    # If we're using epochs to train, validate the dataset length is appropriate.
    if train_args.max_steps == 0:
        for ds in data_sets:
            assert (
                len(ds) > 1
            ), f"Dataset {ds} has length {len(ds)} which is too short for epoch training"

    interleave = datasets.InterleaveDataset(data_sets, data_weights)

    logging.info("Logging 3 samples from the training dataset:")
    for i, sample in enumerate(interleave):
        if i >= 3:
            break
        logging.info(f"Sample {i+1}:")
        for msg in sample.messages:
             logging.info(f"  {msg['role']}: {msg['content']}")

    ds_with_proc = model_pack.wrap_with_data_proc(interleave)
    if data_args.max_samples != -1:
        return datasets.Range(ds_with_proc, data_args.max_samples)
    else:
        return ds_with_proc


def main() -> None:
    # monkey_patches.apply_all_patches()

    # Disable parallelism to avoid deadlocks in DataLoader, apparently
    # multiple processes are forked when using multiple datasets.
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # Log model checkpoints to W&B: we can reduce to model if storage is an issue
    os.environ["WANDB_LOG_MODEL"] = "false"
    os.environ["WANDB_PROJECT"] = "speech_llm"

    config = config_base.get_train_config()

    # patch_trainer_save_fsdp_model()
    transformers.set_seed(config.seed)

    run(config)


def run(config: config_base.TrainConfig):
    logging.info("Starting training on single device")

    # Suppress excessive logging
    # Create output directory if it doesn't exist
    if config.output_dir:
        os.makedirs(config.output_dir, exist_ok=True)
        
    logging_handlers = [logging.StreamHandler()]
    if config.output_dir:
        log_file = os.path.join(config.output_dir, "train.log")
        logging_handlers.append(logging.FileHandler(log_file))

    # Suppress excessive logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=logging_handlers,
        force=True
    )
    # os.environ["TORCH_LOGS"] = "ERROR" if is_local_master else "WARNING"
    transformers.logging.set_verbosity(logging.WARNING)
    hf_datasets.logging.set_verbosity(logging.WARNING)



    logging.info("Instantiating model and processor...")

    # model_pack = model_types.create_model_pack(config)
    # model = model_pack.model
    # The context manager was only needed for FSDP optimization
    with contextlib.nullcontext():

        model_pack = model_types.create_model_pack(config)
        model = model_pack.model


    logging.info("Model and processor instantiated.")

    # Starting W&B. HF Trainer can also do this, but this way we can include the config.
    # Initializing sooner also means more of the stdout logs are captured by W&B.
    if "wandb" in config.report_logs_to:
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "speech_llm"),
            config=dataclasses.asdict(config),
            name=config.exp_name,
            dir="runs",
            tags=config.run_tags,
            save_code=True,
        )

    if config.ignore_data_skip and config.resume_from_load_dir:
        new_shuffle_seed = random.randint(1000, 1999)
        logging.info(
            "Since data skipping is ignored when resuming from a checkpoint,"
            f" randomly setting the train dataset seed to {new_shuffle_seed}."
        )
        config.train_dataset_args.shuffle_seed = new_shuffle_seed
        if wandb.run:
            wandb.run.config.update(
                {"train_dataset_args": dataclasses.asdict(config.train_dataset_args)},
                allow_val_change=True,
            )

    if config.ignore_data_skip and config.resume_from_load_dir:
        new_shuffle_seed = random.randint(1000, 1999)
        logging.info(
            "Since data skipping is ignored when resuming from a checkpoint,"
            f" randomly setting the train dataset seed to {new_shuffle_seed}."
        )
        config.train_dataset_args.shuffle_seed = new_shuffle_seed
        if wandb.run:
            wandb.run.config.update(
                {"train_dataset_args": dataclasses.asdict(config.train_dataset_args)},
                allow_val_change=True,
            )

    model.print_trainable_parameters()

    # Moving to device
    model.to(device=torch.device(config.device))
    logging.info(f"Using device: {model.device}")

    # Register custom datasets
    datasets.register_datasets(config.get_data_sets())

    # Prepare dataset, subsetting if needed
    train_dataset: datasets.SizedIterableDataset
    val_datasets: Dict[str, datasets.SizedIterableDataset] = {}

    train_dataset = prepare_dataset(
        train_args=config,
        model_pack=model_pack,
        data_opts=config.get_train_sets(),
        data_args=config.train_dataset_args,
        verbose=True,
    )
    for val_opt in config.get_val_sets():
        val_dataset = prepare_dataset(
            train_args=config,
            model_pack=model_pack,
            data_opts=[val_opt],
            data_args=config.val_dataset_args,
            verbose=True,
        )
        val_datasets[val_opt.name] = val_dataset
    logging.info(
        f"Loaded {len(config.train_sets)}) data sets, sample limit: {config.train_dataset_args.max_samples} (val sample limit: {config.val_dataset_args.max_samples})"
    )

    logging.info(f"Config Params: {config}")
    trainer_inst = trainer.Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_datasets,
        data_collator=model_pack.data_collator,
        processing_class=model_pack.processor,
        args=transformers.Seq2SeqTrainingArguments(
            dataloader_num_workers=config.num_workers,
            output_dir=str(config.output_dir),
            run_name=config.exp_name,
            optim=config.optimizer,
            num_train_epochs=config.num_epochs,
            max_steps=config.max_steps,
            eval_strategy="steps" if config.val_steps else "no",
            eval_steps=config.val_steps,
            save_strategy="steps" if config.save_steps else "no",
            save_steps=config.save_steps,
            logging_first_step=True,
            logging_dir=str(config.logs_dir),
            logging_steps=config.logging_steps,
            per_device_train_batch_size=(
                config.batch_size if not config.use_dynamic_batch else 1
            ),
            per_device_eval_batch_size=(
                config.val_batch_size
                if not config.use_dynamic_batch
                else 1
            ),
            dataloader_drop_last=config.dataloader_drop_last,
            accelerator_config={
                "split_batches": True,
            },
            gradient_accumulation_steps=config.grad_accum_steps,
            eval_accumulation_steps=config.val_accum_steps,
            learning_rate=config.lr,
            lr_scheduler_type=config.lr_scheduler,
            lr_scheduler_kwargs=config.lr_scheduler_kwargs,
            warmup_steps=0 if config.lr_warmup_steps < 1 else config.lr_warmup_steps,
            warmup_ratio=config.lr_warmup_steps if config.lr_warmup_steps < 1 else 0,
            weight_decay=config.weight_decay,
            fp16=config.fp16_training,
            bf16=config.bf16_training,
            use_cpu=config.device == "cpu",
            seed=config.seed,
            full_determinism=config.full_determinism,
            report_to=config.report_logs_to,
            label_names=["labels"]
        ),
    )

    # Log gate statistics to W&B during training/evaluation steps (master-only)
    trainer_inst.add_callback(GateStatsCallback(model))

    caught_exception = None
    if config.do_train:
        # Training loop
        logging.info("Starting training...")
        t_start = datetime.datetime.now()
        logging.info(f"train start time: {t_start}")

        if config.val_steps:
            trainer_inst.evaluate()

        try:
            if config.full_determinism:
                # Allow non-deterministic operations to issue a warning instead of crashing.
                # This is necessary because some ops like upsample_linear1d don't have
                # deterministic implementations yet.
                torch.use_deterministic_algorithms(True, warn_only=True)

            resume_from_checkpoint = (
                config.model_load_dir
                if config.model_load_dir and config.resume_from_load_dir
                else None
            )
            trainer_inst.train(resume_from_checkpoint=resume_from_checkpoint)
        except Exception as e:
            logging.error(f"Training failed with error: {e}")
            logging.error(f"{traceback.format_exc()}")
            caught_exception = e

        t_end = datetime.datetime.now()
        logging.info(f"train end time: {t_end}")
        logging.info(f"elapsed: {t_end - t_start}")

    save_final_model(trainer_inst, model_pack, config)


    if config.do_eval:
        logging.info("Starting evaluation...")
        t_start = datetime.datetime.now()
        logging.info(f"eval start time: {t_start}")

        # Merge LoRA weights for better inference performance.
        # Note: this is irreversible and changes model saving format
        model.merge_and_unload()
        # changing padding side to left for inference
        model_pack.change_text_padding_side("left")
        
        inference = infer.LocalInference(
            model=model,
            processor=model_pack.processor,
            tokenizer=model_pack.get_text_tokenizer(),
            dtype=device_helpers.get_dtype(config.data_type),
        )

        metrics, output_files = evaluation_module.eval_datasets(
            inference=inference,
            dataset_options=config.get_eval_sets(),
            dataset_args=config.eval_dataset_args,
            batch_size=config.eval_batch_size,
            max_tokens=config.eval_max_tokens,
            temperature=config.eval_temperature,
            output_dir=config.output_dir,
        )
        if device_helpers.is_local_master():
            evaluation_module.print_results(metrics, output_files)

        t_end = datetime.datetime.now()
        logging.info(f"eval end time: {t_end}")
        logging.info(f"elapsed: {t_end - t_start}")

    # finish wandb run if it exists
    if wandb.run:
        wandb.run.finish(exit_code=1 if caught_exception else 0)
    # destroy process group if distributed training


    if caught_exception:
        logging.error(
            f"Training failed earlier, exiting and raising error."
        )
        raise caught_exception


def save_final_model(
    trainer: transformers.Trainer,
    model_pack: model_types.ModelPack,
    config: config_base.TrainConfig,
):
    # saves the model weights correctly (FSDP or otherwise)
    trainer.save_model(config.output_dir)


if __name__ == "__main__":
    main()

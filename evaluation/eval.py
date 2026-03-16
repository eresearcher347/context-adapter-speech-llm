import dataclasses
import datetime
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import simple_parsing
import torch
import torch.distributed as dist
import wandb
from tqdm import tqdm

import data as datasets
from evaluation import eval_metrics
from evaluation import eval_types
from inference import infer
from inference import model_inference

from utils import device_helpers


logging.basicConfig(level=logging.INFO)


@dataclasses.dataclass
class EvalConfig:
    model: str
    eval_sets: List[Dict[str, Any]] = simple_parsing.list_field()
    eval_dataset_args: datasets.EvalDatasetArgs = simple_parsing.field(
        default_factory=datasets.EvalDatasetArgs
    )

    eval_dataset_args: datasets.EvalDatasetArgs = simple_parsing.field(
        default_factory=datasets.EvalDatasetArgs
    )

    def get_eval_sets(self) -> List[datasets.DatasetOptions]:
        return [datasets.DatasetOptions(**ds) for ds in self.eval_sets]

    eval_batch_size: int = 4
    eval_max_tokens: int = 512
    eval_temperature: float = 0.0

    device: str = "cuda"
    data_type: str = "bfloat16"
    use_context_adapter: Optional[bool] = None

    enable_thinking: bool = False
    thinking_regex: Optional[str] = r"<think>(.*)</think>\n\n"

    chat_template: Optional[str] = None

    exp_name: Optional[str] = None
    output_dir: Optional[Path] = None
    logs_dir: Optional[Path] = None
    report_logs_to: List[str] = simple_parsing.list_field()

    def __post_init__(self):
        assert self.data_type in ["bfloat16", "float16", "float32"]

        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        if self.device != "cuda":
            if self.data_type == "bfloat16":
                self.data_type = "float32"

        if device_helpers.is_distributed() and ":" not in self.device:
            self.device = f"{self.device}:{device_helpers.get_local_rank()}"

        if self.exp_name is None:
            self.exp_name = datetime.datetime.now().strftime("exp--%Y-%m-%d--%H-%M-%S")
        if self.output_dir is None:
            self.output_dir = Path("runs") / self.exp_name

        if self.enable_thinking:
            if self.thinking_regex is None:
                raise ValueError(
                    "thinking_regex must be provided if enable_thinking is True"
                )
        else:
            self.thinking_regex = None


def infer_dataset_shard(
    inference: infer.LocalInference,
    dataset_shard_iterator: Generator[List[Tuple[int, datasets.VoiceSample]], None, None],
    max_tokens: Optional[int] = None,
    temperature: float = 0.0,
    progress_bar: Optional[tqdm] = None,
) -> List[eval_types.Sample]:
    results: List[eval_types.Sample] = []
    for batch_input in dataset_shard_iterator:
        batch_indices = [idx for idx, _ in batch_input]
        batch_samples = [sample for _, sample in batch_input]

        batch_references = []
        for sample in batch_samples:
            assistant_message = sample.messages.pop()
            if assistant_message["role"] != "assistant":
                raise ValueError(
                    f"Expected assistant message but got: role={assistant_message['role']}, content={assistant_message['content']}"
                )
            batch_references.append(assistant_message["content"])
        batch_output = inference.infer_batch(
            batch_samples,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        for index, sample, output, reference in zip(
            batch_indices, batch_samples, batch_output, batch_references
        ):
            result = eval_types.Sample(
                index=index,
                question=sample.messages[-1]["content"],
                transcript=sample.audio_transcript or "",
                expected_answer=reference,
                generated_answer=output.text,
                thinking_content=output.thinking_content,
                extra_kwargs=sample.extra_kwargs,
                metrics=output.metrics,
                gate_stats=output.gate_stats,
            )
            results.append(result)

        if progress_bar:
            progress_bar.update(1)
    return results


def infer_dataset(
    inference: infer.LocalInference,
    dataset: datasets.SizedIterableDataset,
    batch_size: int = 1,
    max_tokens: Optional[int] = None,
    temperature: float = 0.0,
) -> List[eval_types.Sample]:

    # Single device assumption
    local_rank = 0
    data_world_size = 1
    data_rank = 0

    progress_bar = tqdm(total=math.ceil(len(dataset) / batch_size))

    # Simple batched iterator
    def batch_iterator(ds, batch_size):
        batch = []
        for i, item in enumerate(ds):
            batch.append((i, item))
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    # We use a simple batch iterator since we are not supporting DDP sharding here
    dataset_shard_iterator = batch_iterator(dataset, batch_size)

    results: List[eval_types.Sample] = infer_dataset_shard(
        inference,
        dataset_shard_iterator,
        max_tokens,
        temperature,
        progress_bar,
    )


    if progress_bar:
        progress_bar.close()
    results.sort(key=lambda x: x.index)
    return results


def eval_datasets(
    inference: infer.LocalInference,
    dataset_options: List[datasets.DatasetOptions],
    dataset_args: datasets.EvalDatasetArgs,
    batch_size: int,
    max_tokens: Optional[int],
    temperature: float,
    output_dir: Optional[Path],
):
    metrics = []
    output_files = []

    for dataset_opt in dataset_options:
        dataset: Union[datasets.GenericDataset, datasets.Range] = datasets.create_dataset(
            dataset_opt.name, dataset_args, verbose=device_helpers.is_local_master()
        )
        if dataset_args.max_samples != -1:
            dataset = datasets.Range(dataset, dataset_args.max_samples)

        results = infer_dataset(
            inference,
            dataset,
            batch_size=batch_size,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        # compute metrics, if specified, and save results only on the first process
        if device_helpers.is_global_master():
            # ensure same order
            dataset_config = dataset.get_config()
            if dataset_config.eval_config:
                eval_result: eval_types.Result = eval_metrics.evaluate_answers(
                    results, dataset_config.eval_config
                )

                prefix = f"Eval: {dataset.name}, "

                score = eval_result.score
                if isinstance(score, dict):
                    for sub_metric, sub_score in score.items():
                        if isinstance(dataset_config.eval_config.metric, list):
                            metric_label = sub_metric
                        else:
                            metric_label = (
                                f"{dataset_config.eval_config.metric}.{sub_metric}"
                            )
                        formatted_score = (
                            f"{sub_score:.2f}"
                            if isinstance(sub_score, (int, float))
                            else str(sub_score)
                        )
                        logging.info(f"{prefix}{metric_label}: {formatted_score}")
                        metrics.append(
                            (
                                f"{dataset.name}.{metric_label}",
                                "null",
                                sub_score,
                            )
                        )
                else:
                    formatted_score = (
                        f"{score:.2f}"
                        if isinstance(score, (int, float))
                        else str(score)
                    )
                    logging.info(
                        f"{prefix}{dataset_config.eval_config.metric}: {formatted_score}"
                    )
                    metrics.append(
                        (
                            f"{dataset.name}.{dataset_config.eval_config.metric}",
                            "null",
                            score,
                        )
                    )

                if wandb.run:
                    wandb.run.log(
                        {
                            "eval_results": wandb.Table(
                                columns=["metric", "augmentation", "score"],
                                data=metrics,
                            )
                        }
                    )


        if device_helpers.is_global_master() and output_dir:
            output_name = f"{dataset.name}.json"
            output_file = os.path.join(output_dir, output_name)
            with open(output_file, "w") as f:
                results_json = [result.to_dict() for result in results]
                json.dump(results_json, f, ensure_ascii=False, indent=2)
            print(f"Results saved to {output_file}")
            output_files.append(output_file)
            if wandb.run:
                wandb.run.save(output_file)

    if device_helpers.is_global_master() and output_dir:
        metrics_file = os.path.join(output_dir, "metrics.json")
        with open(metrics_file, "w") as f:
            # Convert metrics list of tuples to a list of dicts for better JSON readability
            metrics_json = [
                {"metric": m[0], "augmentation": m[1], "score": m[2]} for m in metrics
            ]
            json.dump(metrics_json, f, ensure_ascii=False, indent=2)
        print(f"Metrics saved to {metrics_file}")
        output_files.append(metrics_file)

    return metrics, output_files


def print_results(metrics: List[Tuple[str, str, float]], output_files: List[str]):
    print("Evaluation Scores:\n")
    for metric_name, augmentation_name, score in metrics:
        print(f"  {metric_name}, {augmentation_name}: {score}")
    print("Output Files:\n")
    for output_file in output_files:
        print(f"  {output_file}")


def main(override_sys_args: Optional[List[str]] = None):
    # monkey_patches.apply_all_patches()

    config = simple_parsing.parse(
        EvalConfig, add_config_path_arg=True, args=override_sys_args
    )

    if device_helpers.is_distributed() and not dist.is_initialized():
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
        torch.cuda.set_device(device_helpers.get_local_rank())

    if device_helpers.is_global_master():
        if config.output_dir:
            config.output_dir.mkdir(parents=True, exist_ok=True)
        if "wandb" in config.report_logs_to:
            wandb.init(
                project=os.getenv("WANDB_PROJECT", "ultravox"),
                config=dataclasses.asdict(config),
                name=config.exp_name,
                dir="runs",
                save_code=True,
            )

    inference = model_inference.ModelInference(
        config.model,
        device=config.device,
        data_type=config.data_type,
        use_context_adapter=config.use_context_adapter,
        chat_template=config.chat_template,
        enable_thinking=config.enable_thinking,
        thinking_regex=config.thinking_regex,
    )

    metrics, output_files = eval_datasets(
        inference=inference,
        dataset_options=config.get_eval_sets(),
        dataset_args=config.eval_dataset_args,
        batch_size=config.eval_batch_size,
        max_tokens=config.eval_max_tokens,
        temperature=config.eval_temperature,
        output_dir=config.output_dir,
    )

    if device_helpers.is_global_master():
        print_results(metrics, output_files)

        if wandb.run:
            wandb.run.finish()

    if device_helpers.is_distributed():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

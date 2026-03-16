# Adapted from the UltraVox repository (MIT License)
# Original source: https://github.com/fixie-ai/ultravox/model/data/registry.py

import dataclasses
import logging
from typing import Dict, List, Optional
from pathlib import Path

from data import dataset as datasets
from data import types,text_proc
from data.all_datasets import librisqa,speechcolab_gigaspeech,openslr_librispeech_asr

DATASET_MAP: Dict[str, types.DatasetConfig] = {}


def register_datasets(data_sets: List[types.DatasetConfig]):
    for config in data_sets:
        name = config.name
        assert name not in DATASET_MAP, f"Dataset {name} already registered"
        DATASET_MAP[name] = config


def unregister_datasets(datasets: List[str]):
    for name in datasets:
        del DATASET_MAP[name]


def _merge_configs(configs: List[types.DatasetConfig]) -> types.DatasetConfig:
    merged_config = dataclasses.replace(configs[0])
    for config in configs[1:]:
        for field in dataclasses.fields(config):
            value = getattr(config, field.name)
            if field.name != "base" and value is not None:
                merged_config = dataclasses.replace(
                    merged_config, **{field.name: value}
                )
    return merged_config


def create_dataset(
    name: str,
    args: types.VoiceDatasetArgs,
    audio_root: Optional[str] = None,
    verbose: bool = False,
) -> datasets.GenericDataset:
    if name == "dummy":
        return datasets.LibriSpeechDummyDataset(args)
    assert name in DATASET_MAP, f"Unknown dataset: {name}"
    # Make a list of configs from root->base.
    configs: List[types.DatasetConfig] = []
    temp: Optional[str] = name
    while temp:
        config = DATASET_MAP[temp]
        configs.insert(0, config)
        temp = config.base
    # Set the root config, and then apply any non-None overrides from the subclasses.
    merged_config = _merge_configs(configs)
    # Sanity check.
    if not merged_config.path:
        raise ValueError(f"Dataset {name} has no path")
    if not merged_config.splits:
        raise ValueError(f"Dataset {name} has no splits")

    if args.asr_prompts_path:
        custom_path = Path(args.asr_prompts_path)
        if not custom_path.exists():
            raise FileNotFoundError(f"ASR prompts file not found at {custom_path}")
        text_proc.ASR_PROMPTS_PATH = custom_path
        text_proc._load_asr_prompts.cache_clear()

    if audio_root:
        merged_config.audio_root = audio_root

    if (
        (
            args.split == types.DatasetSplit.TRAIN
            or args.split == types.DatasetSplit.VALIDATION
        )
        and args.language_aware_user_prompts
        and merged_config.user_template is not None
    ):
        merged_config.user_template = types.LANGUAGE_AWARE_USER_PROMPT_MAPPING.get(
            merged_config.user_template, merged_config.user_template
        )

    if verbose:
        logging.info(f"Creating dataset {name} with config:\n{merged_config}")
    dataset = datasets.GenericDataset(args, merged_config)
    return dataset


register_datasets(librisqa.configs)
register_datasets(speechcolab_gigaspeech.configs)
register_datasets(openslr_librispeech_asr.configs)

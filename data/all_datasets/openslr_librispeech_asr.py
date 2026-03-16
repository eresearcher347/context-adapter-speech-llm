"""
Configuration for the LibriSQA dataset.
https://huggingface.co/datasets/openslr/librispeech_asr

"""
from data import types

# Base config for the openslr/librispeech_asr dataset on HF.
LS_BASE_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr",
    path="openslr/librispeech_asr",
    transcript_template="{{text_proc.format_asr_text(text)}}",
    assistant_template="{{text_proc.format_asr_text(text)}}",
    user_template=types.TRANSCRIPTION_USER_TEMPLATE,
    user_template_args={"transcript_language": "English"},
    eval_config=types.EvalConfig(metric="wer", args={"lang_id": "en"}),
)

# Clean splits
LS_CLEAN_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr-clean",
    base="openslr-librispeech-asr",
    subset="clean",
    splits=[
        types.DatasetSplitConfig(
            name="train.100", num_samples=28_539, split=types.DatasetSplit.TRAIN
        ),
        types.DatasetSplitConfig(
            name="train.360", num_samples=104_014, split=types.DatasetSplit.TRAIN
        ),
        types.DatasetSplitConfig(
            name="validation", num_samples=2_703, split=types.DatasetSplit.VALIDATION
        ),
        types.DatasetSplitConfig(name="test", num_samples=2_620),
    ],
)

# Other splits
LS_OTHER_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr-other",
    base="openslr-librispeech-asr",
    subset="other",
    splits=[
        types.DatasetSplitConfig(
            name="train.500", num_samples=148_688, split=types.DatasetSplit.TRAIN
        ),
        types.DatasetSplitConfig(
            name="validation", num_samples=2_864, split=types.DatasetSplit.VALIDATION
        ),
        types.DatasetSplitConfig(name="test", num_samples=2_939),
    ],
)

# Transcription variants
LS_CLEAN_TRANS_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr-clean-transcription",
    base="openslr-librispeech-asr-clean",
    user_template=types.TRANSCRIPTION_USER_TEMPLATE,
)

LS_OTHER_TRANS_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr-other-transcription",
    base="openslr-librispeech-asr-other",
    user_template=types.TRANSCRIPTION_USER_TEMPLATE,
)

# Continuation variants
LS_CLEAN_CONT_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr-clean-continuation",
    base="openslr-librispeech-asr-clean",
)

LS_OTHER_CONT_CONFIG = types.DatasetConfig(
    name="openslr-librispeech-asr-other-continuation",
    base="openslr-librispeech-asr-other",
)

configs = [
    LS_BASE_CONFIG,
    LS_CLEAN_CONFIG,
    LS_OTHER_CONFIG,
    LS_CLEAN_TRANS_CONFIG,
    LS_OTHER_TRANS_CONFIG,
    LS_CLEAN_CONT_CONFIG,
    LS_OTHER_CONT_CONFIG,
]

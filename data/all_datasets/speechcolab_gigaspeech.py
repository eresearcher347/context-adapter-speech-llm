"""
Configuration for the GigaSpeech dataset.
https://huggingface.co/datasets/speechcolab/gigaspeech
"""
from data import types

SPEECHCOLAB_GIGASPEECH_M_CONFIG = types.DatasetConfig(
    name="speechcolab-gigaspeech-m",
    path="speechcolab/gigaspeech",
    subset="m",
    splits=[
        types.DatasetSplitConfig(name="train", num_samples=680_072),
        types.DatasetSplitConfig(
            name="validation", num_samples=6_750, split=types.DatasetSplit.VALIDATION
        ),
        types.DatasetSplitConfig(
            name="test", num_samples=25_619, split=types.DatasetSplit.TEST
        ),
    ],
    audio_field="audio",
    transcript_template="{{text_proc.format_asr_text(text)}}",
    assistant_template="{{text_proc.format_asr_text(text)}}",
    user_template_args={"transcript_language": "English"},
    user_template=types.TRANSCRIPTION_USER_TEMPLATE,
    eval_config=types.EvalConfig(metric="wer", args={"lang_id": "en"}),
)

configs = [SPEECHCOLAB_GIGASPEECH_M_CONFIG]

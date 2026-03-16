"""
Configuration for the LibriSQA dataset.
https://huggingface.co/datasets/ZihanZhao/LibriSQA
"""
from datasets import Features, Value

from data import types

LIBRISQA_FEATURES = Features(
    {
        "text": Value("string"),
        "duration": Value("float64"),
        "question": Value("string"),
        "answer": Value("string"),
        "speech_path": Value("string"),
        # Optional fields present in some records.
        "question_and_option": Value("string"),
        "answer_and_analysis": Value("string"),
    }
)


LIBRISQA_BASE_CONFIG = types.DatasetConfig(
    name="librisqa",
    path="ZihanZhao/LibriSQA",
    transcript_template="{{text_proc.format_asr_text(text)}}",
    assistant_template="{{text_proc.format_asr_text(answer)}}",
    user_template=(
        "Answer the following question using the provided context:\n\n"
        "Question: {{text_proc.format_asr_text(question)}}\n\n"
        f"Context: {types.AUDIO_PLACEHOLDER}"
    ),
    user_template_args={"transcript_language": "English"},
    audio_field=None,
    audio_path_field="speech_path",
    audio_root="/mnt/data/LibriSpeech",
    streaming=False,
    features=LIBRISQA_FEATURES,
    eval_config=types.EvalConfig(
        metric=["exact_match", "bert_score", "rouge"],
    ),
)


LIBRISQA_PART1_CONFIG = types.DatasetConfig(
    name="librisqa-part1",
    base="librisqa",
    splits=[
        types.DatasetSplitConfig(
            name="partI.train[:90%]",
            num_samples=93_612,
            split=types.DatasetSplit.TRAIN,
        ),
        types.DatasetSplitConfig(
            name="partI.train[90%:]",
            num_samples=10_402,
            split=types.DatasetSplit.VALIDATION,
        ),
        types.DatasetSplitConfig(
            name="partI.test",
            num_samples=2_620,
            split=types.DatasetSplit.TEST,
        ),
    ],
)


LIBRISQA_PART2_CONFIG = types.DatasetConfig(
    name="librisqa-part2",
    base="librisqa",
    user_template=(
        "Answer the following question using the provided context:\n\n"
        "{{question_and_option}}\n\n"
        f"Context: {types.AUDIO_PLACEHOLDER}"
    ),
    assistant_template="{{answer_and_analysis}}",
    splits=[
        types.DatasetSplitConfig(
            name="partII.train[:90%]",
            num_samples=93_612,
            split=types.DatasetSplit.TRAIN,
        ),
        types.DatasetSplitConfig(
            name="partII.train[90%:]",
            num_samples=10_402,
            split=types.DatasetSplit.VALIDATION,
        ),
        types.DatasetSplitConfig(
            name="partII.test",
            num_samples=2_620,
            split=types.DatasetSplit.TEST,
        ),
    ],
    eval_config=types.EvalConfig(
        metric=["librisqa", "bleu", "rouge", "bert_score"],
        extra_kwargs_map={"answer": "answer"},
    ),
)


configs = [
    LIBRISQA_BASE_CONFIG,
    LIBRISQA_PART1_CONFIG,
    LIBRISQA_PART2_CONFIG,
]
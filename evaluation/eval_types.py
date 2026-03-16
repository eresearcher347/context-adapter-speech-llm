import dataclasses
from typing import Any, Dict, List, Optional, Union

@dataclasses.dataclass
class Sample:
    index: int  # index of the sample in the dataset, used for preserving order after ddp all_gather
    question: str
    transcript: str
    generated_answer: str
    expected_answer: str
    history: List[Dict[str, str]] = dataclasses.field(default_factory=list)
    thinking_content: Optional[str] = None
    extra_kwargs: Optional[Dict[str, Any]] = None  # for datasets like Voicebench
    extracted_generated_answer: Optional[str] = None
    extracted_expected_answer: Optional[str] = None
    metrics: Optional[Dict[str, float]] = None
    gate_stats: Optional[Dict[str, float]] = None

    def to_dict(self):
        return dataclasses.asdict(self)


@dataclasses.dataclass
class InstructResult:
    """Score is a 0-1 evaluation of the accuracy of the generated answer, or None if an error occurred."""

    score: float
    reason: str


@dataclasses.dataclass
class WerResult:
    """Score is Word Error Rate (%) for the generated transcript."""

    score: float


@dataclasses.dataclass
class ExactMatchResult:
    """Score is the 0-1 evaluation of the accuracy of the generated answer being equal to expected answer."""

    score: float
    reason: str


@dataclasses.dataclass
class BleuResult:
    """
    Score is the BLEU score for the generated answer.
    Note: BLEU is supposed to be computed on a corpus level, not on a single sample.
    """

    score: float


@dataclasses.dataclass
class RougeResult:
    """
    Score is a mapping of ROUGE variants (e.g., rouge1, rouge2, rougeL) to values.
    """

    score: Dict[str, float]


@dataclasses.dataclass
class MeanResult:
    """Score is the mean of the scores of the samples."""

    score: Union[float, Dict[str, float]]


@dataclasses.dataclass
class BertScoreResult:
    """Score is the average F1 BERTScore for the generated answers."""

    score: float


Result = Union[
    InstructResult,
    WerResult,
    ExactMatchResult,
    BleuResult,
    RougeResult,
    MeanResult,
    BertScoreResult,
]

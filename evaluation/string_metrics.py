import argparse
import json
import re
from typing import Any, Dict, List, Tuple

import evaluate
import sacrebleu
import whisper_normalizer.basic as whisper_basic
import whisper_normalizer.english as whisper_english

from evaluation import eval_types

# Arabic diacritic marks
arabic_diacritics = re.compile(r"[\u064B-\u065F\u0670]")


def remove_diacritics(text):
    return arabic_diacritics.sub("", text)


def normalize_samples(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> Tuple[List[str], List[str]]:
    """Compute WER or CER using Whisper's text normalization."""
    lang_id = args.get("lang_id", "<undefined>").lower()  # Ensure case-insensitive

    # Initialize the appropriate text normalizer
    if lang_id == "en":
        normalizer = whisper_english.EnglishTextNormalizer()
    else:
        normalizer = whisper_basic.BasicTextNormalizer()

    references = [sample.expected_answer for sample in samples]
    hypotheses = [sample.generated_answer for sample in samples]

    if lang_id == "ar":
        references = [remove_diacritics(ref) for ref in references]
        hypotheses = [remove_diacritics(hyp) for hyp in hypotheses]

    # Normalize both reference and hypothesis
    references = [normalizer(ref) for ref in references]
    hypotheses = [normalizer(hyp) for hyp in hypotheses]

    # Languages where we compute CER (space-separated characters)
    if lang_id in ["zh", "ja", "th", "lo", "my"]:
        # Convert to space-separated characters for CER
        references = [" ".join(list(ref)) for ref in references]
        hypotheses = [" ".join(list(hyp)) for hyp in hypotheses]

    # Cap the length of the hypothesis to some multiple of the reference length
    cap_hypothesis_len = args.get("cap_hypothesis_len", None)
    if cap_hypothesis_len is not None:
        hypotheses = [
            hyp[: int(len(ref) * cap_hypothesis_len)]
            for hyp, ref in zip(hypotheses, references)
        ]

    # Handle empty strings
    references = [e if e.strip() else "<silence>" for e in references]
    hypotheses = [s if s.strip() else "<silence>" for s in hypotheses]

    return references, hypotheses

def wer(samples: List[eval_types.Sample], args: Dict[str, Any]) -> eval_types.WerResult:
    """Compute WER or CER using Whisper's text normalization."""
    references, hypotheses = normalize_samples(samples, args)

    # Compute WER using space-separated words
    wer_metric = evaluate.load("wer")
    wer_score = wer_metric.compute(predictions=hypotheses, references=references)
    return eval_types.WerResult(score=wer_score * 100)


def match_last_word(sample: eval_types.Sample) -> eval_types.ExactMatchResult:
    # Handle the case where generated_answer might be a boolean
    generated_answer_str = (
        str(sample.generated_answer).lower()
        if isinstance(sample.generated_answer, bool)
        else sample.generated_answer.lower()
    )
    last_words = re.findall(r"\b\w+\b(?=\W*$)", generated_answer_str)

    # Handle the case where expected_answer might be a boolean
    expected_answer_str = (
        str(sample.expected_answer).lower()
        if isinstance(sample.expected_answer, bool)
        else sample.expected_answer.lower()
    )
    expected_tf = re.findall(r"\b\w+\b(?=\W*$)", expected_answer_str)[-1]

    if not last_words:
        return eval_types.ExactMatchResult(score=0, reason="No last word found")

    last_word: str = last_words[-1]
    if last_word in ["yes", "true"]:
        last_word = "true"
    elif last_word in ["no", "false"]:
        last_word = "false"
    else:
        return eval_types.ExactMatchResult(score=0, reason="Last word not true/false")

    return eval_types.ExactMatchResult(
        score=last_word == expected_tf, reason="exact_match check"
    )


def partial_match(sample: eval_types.Sample) -> eval_types.ExactMatchResult:
    """Compute partial match score where expected answer should be part of generated answer.

    Returns a score of 1 if the expected answer is contained within the generated answer
    (case-insensitive), and 0 otherwise.
    """
    generated = sample.generated_answer.lower().strip()
    expected = sample.expected_answer.lower().strip()

    return eval_types.ExactMatchResult(
        score=int(expected in generated), reason="partial_match check"
    )


def bleu(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.BleuResult:
    """
    Compute corpus BLEU score for a list of samples.
    """
    references, hypotheses = normalize_samples(samples, args)
    references = [references]
    score = sacrebleu.corpus_bleu(
        hypotheses=hypotheses, references=references, **args
    ).score
    return eval_types.BleuResult(score=score)


def rouge(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.RougeResult:
    """
    Compute ROUGE scores (e.g., ROUGE-1/2/L) for a list of samples.
    """
    rouge_metric = evaluate.load("rouge")
    references, predictions = normalize_samples(samples, args)

    compute_kwargs: Dict[str, Any] = {
        "predictions": predictions,
        "references": references,
        "use_aggregator": True,
    }

    rouge_types = args.get("rouge_types")
    if rouge_types is not None:
        compute_kwargs["rouge_types"] = rouge_types
    if "use_stemmer" in args:
        compute_kwargs["use_stemmer"] = args["use_stemmer"]

    result = rouge_metric.compute(**compute_kwargs)

    selected_keys = rouge_types or [key for key in result.keys()]
    scores = {key: result[key] * 100 for key in selected_keys if key in result}
    return eval_types.RougeResult(score=scores)


def exact_match(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.MeanResult:
    """
    Compute exact match score for a list of samples.
    """
    exact_match_metric = evaluate.load("exact_match")
    references, predictions = normalize_samples(samples, args)

    result = exact_match_metric.compute(predictions=predictions, references=references)
    return eval_types.MeanResult(score=result["exact_match"])


def bert_score(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.BertScoreResult:
    """
    Compute BERTScore for a list of samples.
    """
    bertscore_metric = evaluate.load("bertscore")
    references, predictions = normalize_samples(samples, args)

    model_type = args.get("model_type", "roberta-large")
    results = bertscore_metric.compute(
        predictions=predictions, references=references, model_type=model_type
    )
    return eval_types.BertScoreResult(score=sum(results["f1"]) / len(results["f1"]))


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate JSON files using WER and BLEU."
    )
    parser.add_argument("input_file", type=str, help="Path to the input JSON file.")
    parser.add_argument(
        "--metric",
        type=str,
        choices=["wer", "bleu"],
        required=True,
        help="Metric to compute.",
    )
    parser.add_argument(
        "--lang_id", type=str, default="en", help="Language ID (e.g., en, zh, ja)."
    )
    args = parser.parse_args()

    with open(args.input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    samples = [eval_types.Sample(**sample) for sample in data]

    if args.metric == "wer":
        result = wer(samples, {"lang_id": args.lang_id})
    else:
        result = bleu(samples, {"tokenize": args.lang_id})

    print(f"{args.metric.upper()} Score: {result.score}")



def _encode_labels(
    references: List[str], predictions: List[str]
) -> Tuple[List[int], List[int]]:
    unique_labels = sorted(list(set(references + predictions)))
    label_to_id = {label: i for i, label in enumerate(unique_labels)}
    return [label_to_id[l] for l in references], [label_to_id[l] for l in predictions]


def accuracy(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.MeanResult:
    """
    Compute accuracy for a list of samples.
    """
    accuracy_metric = evaluate.load("accuracy")
    references, predictions = normalize_samples(samples, args)
    references, predictions = _encode_labels(references, predictions)

    result = accuracy_metric.compute(predictions=predictions, references=references)
    return eval_types.MeanResult(score=result["accuracy"])


def precision(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.MeanResult:
    """
    Compute precision for a list of samples.
    """
    precision_metric = evaluate.load("precision")
    references, predictions = normalize_samples(samples, args)
    references, predictions = _encode_labels(references, predictions)

    # Default to weighted average if not specified
    average = args.get("average", "weighted")
    result = precision_metric.compute(
        predictions=predictions, references=references, average=average
    )
    return eval_types.MeanResult(score=result["precision"])


def recall(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.MeanResult:
    """
    Compute recall for a list of samples.
    """
    recall_metric = evaluate.load("recall")
    references, predictions = normalize_samples(samples, args)
    references, predictions = _encode_labels(references, predictions)

    # Default to weighted average if not specified
    average = args.get("average", "weighted")
    result = recall_metric.compute(
        predictions=predictions, references=references, average=average
    )
    return eval_types.MeanResult(score=result["recall"])


def f1(samples: List[eval_types.Sample], args: Dict[str, Any]) -> eval_types.MeanResult:
    """
    Compute F1 score for a list of samples.
    """
    f1_metric = evaluate.load("f1")
    references, predictions = normalize_samples(samples, args)
    references, predictions = _encode_labels(references, predictions)

    # Default to weighted average if not specified
    average = args.get("average", "weighted")
    result = f1_metric.compute(
        predictions=predictions, references=references, average=average
    )
    return eval_types.MeanResult(score=result["f1"])


def librisqa_metrics(
    samples: List[eval_types.Sample], args: Dict[str, Any]
) -> eval_types.MeanResult:
    """
    Compute Accuracy and F1 specific to LibriSQA Part II.
    Extracts "Option <X>" from the answer and compares.
    """
    extracted_refs = []
    extracted_preds = []

    # Regex patterns for predictions

    patterns = [
        re.compile(r"answer is option\s+([a-d])", re.IGNORECASE),
    ]

    for sample in samples:
        # 1. Extract Reference (Ground Truth)
        # Check if the clean answer (e.g., "B") was passed via extra_kwargs
        if sample.extra_kwargs and "answer" in sample.extra_kwargs:
            ref_label = sample.extra_kwargs["answer"].strip().upper()
        else:
            ref_label = "NONE"

        # 2. Extract Prediction
        # Try patterns in order. The first two are stronger signals.
        pred_label = "NONE"
        
        # Lowercase the generated answer for case-insensitive matching
        gen_answer_lower = sample.generated_answer.lower()
        
        for p in patterns:
            matches = p.findall(gen_answer_lower)
            if matches:
                # If we match explicitly "The answer is...", pick that one.
                # If multiple, maybe just take the first one found by this strong pattern?
                # Usually "The answer is Option B" appears once.
                pred_label = matches[0].upper()
                break
        
        extracted_refs.append(ref_label)
        extracted_preds.append(pred_label)
        
        # Populate the extracted answer fields on the sample for the output
        sample.extracted_expected_answer = ref_label
        sample.extracted_generated_answer = pred_label

    # Use existing metric functions or evaluate directly
    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")
    
    # Encode labels
    possible_labels = ["A", "B", "C", "D"]
    label_to_id = {label: i for i, label in enumerate(possible_labels)}
    
    
    label_to_id = {label: i for i, label in enumerate(possible_labels)}

    def encode(l):
        return label_to_id.get(l, -1)

    encoded_refs = [encode(l) for l in extracted_refs]
    encoded_preds = [encode(l) for l in extracted_preds]
    
    acc_result = accuracy_metric.compute(predictions=encoded_preds, references=encoded_refs)
    # Average=macro for multiclass
    f1_result = f1_metric.compute(predictions=encoded_preds, references=encoded_refs, average="macro")
    
    return eval_types.MeanResult(score={
        "accuracy": acc_result["accuracy"] * 100,
        "f1": f1_result["f1"] * 100
    })


if __name__ == "__main__":
    main()

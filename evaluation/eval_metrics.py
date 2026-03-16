from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Callable, Dict, List

from data import types
from evaluation import eval_types
from evaluation import string_metrics

METRIC_REGISTRY: Dict[str, Callable[[eval_types.Sample], eval_types.Result]] = {
    "exact_match_last_word": string_metrics.match_last_word,
    "partial_match": string_metrics.partial_match,
}

CORPUS_METRIC_REGISTRY: Dict[
    str, Callable[[List[eval_types.Sample], Dict[str, Any]], eval_types.Result]
] = {
    "bleu": string_metrics.bleu,
    "wer": string_metrics.wer,
    "rouge": string_metrics.rouge,
    "exact_match": string_metrics.exact_match,
    "bert_score": string_metrics.bert_score,
    "accuracy": string_metrics.accuracy,
    "precision": string_metrics.precision,
    "recall": string_metrics.recall,
    "f1": string_metrics.f1,
    "librisqa": string_metrics.librisqa_metrics,
}


def evaluate_answer(sample: eval_types.Sample, metric: str) -> eval_types.Result:
    if metric in METRIC_REGISTRY:
        return METRIC_REGISTRY[metric](sample)
    else:
        raise ValueError(f"Unknown metric: {metric}")


def evaluate_answers(
    samples: List[eval_types.Sample], metric_config: types.EvalConfig
) -> eval_types.Result:
    if isinstance(metric_config.metric, list):
        scores = {}
        for metric in metric_config.metric:
            single_config = types.EvalConfig(metric=metric, args=metric_config.args)
            result = evaluate_answers(samples, single_config)
            if isinstance(result.score, dict):
                for sub_metric, sub_score in result.score.items():
                    scores[f"{metric}.{sub_metric}"] = sub_score
            else:
                scores[metric] = result.score
        return eval_types.MeanResult(score=scores)

    if metric_config.metric in CORPUS_METRIC_REGISTRY:
        metric_func = CORPUS_METRIC_REGISTRY[metric_config.metric]
        return metric_func(samples, metric_config.args)
    elif metric_config.metric in METRIC_REGISTRY:
        metric_fn = METRIC_REGISTRY[metric_config.metric]
        partial_metric_fn = partial(metric_fn, **metric_config.args)
        with ThreadPoolExecutor() as executor:
            results = list(executor.map(partial_metric_fn, samples))

        total_score = sum(result.score for result in results)
        return eval_types.MeanResult(score=total_score / len(samples))
    else:
        raise ValueError(f"Unknown metric: {metric_config.metric}")

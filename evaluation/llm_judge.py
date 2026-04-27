import argparse
import json
import logging
import os
import random
from pathlib import Path
from typing import Literal, Optional, List, Dict, Any

from dotenv import load_dotenv
load_dotenv()  # loads OPENAI_API_KEY (and others) from .env if present

import pandas as pd
from pydantic import BaseModel, Field
import outlines
from tqdm import tqdm


# ==========================================
# Schema Definitions
# ==========================================

class RawJudgeOutput(BaseModel):
    winner: Literal["A", "B", "tie"] = Field(description="The winning candidate")
    intent_preserved_A: Literal["yes", "partial", "no"] = Field(description="Intent preservation of candidate A")
    intent_preserved_B: Literal["yes", "partial", "no"] = Field(description="Intent preservation of candidate B")
    critical_error_A: bool = Field(description="Did A have a critical error?")
    critical_error_B: bool = Field(description="Did B have a critical error?")
    confidence: Literal["low", "medium", "high"] = Field(description="Confidence in the judgment")
    reasoning: str = Field(description="Reasoning for the decision")


# ==========================================
# Prompts
# ==========================================

# QA_PROMPT = """You are an impartial evaluator judging two candidate answers to a question.

# Criteria:
# - Semantic correctness
# - Alignment with the reference answer
# - Relevance to the question
# - Preservation of intent
# - Contradiction detection and critical omissions
# - Avoid penalizing short answers if they capture the full meaning.
# - Do NOT prefer an answer simply because it is longer.
# - Choose 'tie' if neither is clearly better or both are equally bad.
# - Do NOT be influenced by the order of Candidate A and Candidate B.

# Context (if any):
# {context}

# Question:
# {question}

# Reference Answer:
# {reference_text}

# Candidate A:
# {candidate_a}

# Candidate B:
# {candidate_b}

# Evaluate both candidates and output a JSON object following the schema."""
QA_PROMPT = """You are an impartial evaluator judging two candidate answers to a question.

Your goal is to determine which candidate better preserves the correct meaning and intent of the reference answer.

Focus on semantic correctness, not surface similarity. Two answers may look similar, but small differences in meaning, correctness, or completeness can be important.

Evaluation criteria (in priority order):
1. Semantic correctness and factual alignment with the reference answer.
2. Correctness of key information (entities, facts, numbers, claims).
3. Detection of contradictions, misleading statements, or critical omissions.
4. Relevance to the question and preservation of intent.
5. Minor wording differences are acceptable if meaning is preserved.
6. Do not prefer an answer simply because it is longer, more fluent, or stylistically better.

Important:
- If one candidate is better on any high-priority factor, select it.
- Pay close attention to subtle differences, especially when the two answers appear similar.
- Use "tie" only when both candidates are truly equivalent in meaning quality or equally incorrect.
- Do not be influenced by the order of Candidate A and Candidate B.

Context (if any):
{context}

Question:
{question}

Reference Answer:
{reference_text}

Candidate A:
{candidate_a}

Candidate B:
{candidate_b}

Evaluate both candidates and output a JSON object following the schema."""

# ASR_PROMPT = """
# You are an expert impartial evaluator comparing two transcripts.

# Your task is to decide which candidate better preserves the meaning of the reference utterance.

# Decision rules (highest priority first):
# 1. Prefer the candidate with correct intent.
# 2. Strongly penalize wrong negation, wrong numbers, dates, names, locations, or entities.
# 3. Penalize omissions that change meaning.
# 4. Minor wording differences and paraphrases are acceptable.
# 5. Grammar and style matter little unless they affect meaning.

# Important:
# - Choose A or B whenever one candidate is even slightly better overall.
# - Use 'tie' only when both candidates are genuinely equivalent in meaning quality or equally wrong.
# - Do not be influenced by candidate order.

# Reference:
# {reference_text}

# Candidate A:
# {candidate_a}

# Candidate B:
# {candidate_b}

# Return JSON following schema only.
# """

# this prompt worked good for qwen in non zero wer
# ASR_PROMPT = """
# You are an expert impartial evaluator comparing two transcripts.

# Your task is to decide which candidate better preserves the meaning of the reference utterance.

# Decision rules (highest priority first):
# 1. Prefer the candidate with correct intent.
# 2. Strongly penalize wrong negation, numbers, dates, names, locations, or entities.
#    - If candidates differ on these, prefer the one closer to the reference.
#    - Do NOT return 'tie' unless both are equally incorrect.
# 3. Penalize omissions that change meaning.
# 4. Minor wording differences and paraphrases are acceptable.

# Important:
# - If one candidate is better on any high-priority factor, select it.
# - Use 'tie' only when both candidates are truly equivalent or equally wrong.
# - Do not be influenced by candidate order.

# Reference:
# {reference_text}

# Candidate A:
# {candidate_a}

# Candidate B:
# {candidate_b}

# Return JSON following schema only.
# """

# ASR_PROMPT = """
# You are an expert impartial evaluator comparing two transcripts.

# Your task is to decide which candidate better preserves the meaning and intended message of the reference utterance.

# Focus on semantic correctness, not surface similarity. Two candidates may look very similar, but small differences in meaning-bearing details can still matter.

# Decision rules (highest priority first):
# 1. Prefer the candidate with correct intent and intended message.
# 2. Strongly penalize wrong negation, numbers, dates, names, locations, or entities.
#    - If candidates differ on these, prefer the one closer to the reference.
#    - Do NOT return 'tie' unless both are equally correct or equally incorrect on these details.
# 3. Penalize omissions or substitutions that change meaning.
# 4. Minor wording differences and paraphrases are acceptable if meaning is preserved.
# 5. Do not reward a candidate simply for matching the reference more closely in wording if meaning is not improved.

# Important:
# - Pay close attention to subtle meaning differences, especially when the two candidates are very similar on the surface.
# - If one candidate is better on a high-priority semantic factor, select it.
# - Use 'tie' only when both candidates are truly equivalent in meaning quality or equally wrong.
# - Do not be influenced by candidate order.

# Reference:
# {reference_text}

# Candidate A:
# {candidate_a}

# Candidate B:
# {candidate_b}

# Return JSON following schema only.
# """

ASR_PROMPT = """
You are an expert impartial evaluator comparing two ASR transcripts.

Your task is to decide which candidate better preserves the intended meaning of the reference utterance.

Focus on semantic correctness, not surface similarity. Two candidates may look very similar, but small differences in meaning-bearing details can still matter.

Decision rules, in priority order:
1. Prefer the candidate that better preserves the intent and intended message.
2. Strongly penalize wrong negation, numbers, dates, names, locations, or entities.
   - If candidates differ on these details, prefer the one closer to the reference.
   - Do not return "tie" unless both are equally correct or equally incorrect on these details.
3. Penalize omissions, substitutions, or additions that change meaning.
4. Minor wording differences and paraphrases are acceptable only if meaning is preserved.
5. Do not prefer a candidate only because it is more fluent or stylistically cleaner.

Important:
- Choose A or B whenever one candidate is better on any meaning-bearing factor.
- Use "tie" only when both candidates are genuinely equivalent in semantic quality or equally wrong.
- Do not be influenced by candidate order.

Reference:
{reference_text}

Candidate A:
{candidate_a}

Candidate B:
{candidate_b}

Return JSON following schema only.
"""

# ==========================================
# Outlines Model Setup
# ==========================================

class _GeneratorWrapper:
    """Thin wrapper that pairs an outlines Generator with its backend name,
    so callers can pass the correct token-limit kwarg."""
    def __init__(self, generator, backend: str):
        self._generator = generator
        self.backend = backend

    def __call__(self, prompt, **kwargs):
        return self._generator(prompt, **kwargs)


def setup_outlines_model(backend: str, model_name: str) -> _GeneratorWrapper:
    if backend == "openai":
        import openai as openai_lib
        import outlines.models as models
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY is not set. Add it to your .env file or export it before running."
            )
        # outlines 1.x: pass a real openai.OpenAI client via from_openai()
        client = openai_lib.OpenAI(api_key=api_key)
        model = models.from_openai(client, model_name)
    elif backend == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            dtype=torch.float16
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = outlines.models.Transformers(hf_model, tokenizer)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    from outlines.generator import Generator
    generator = Generator(model, output_type=RawJudgeOutput)
    return _GeneratorWrapper(generator, backend)

# ==========================================
# Evaluation Logic
# ==========================================

def generate_with_retry(generator: _GeneratorWrapper, prompt, max_retries=3):
    import traceback
    # Newer OpenAI models (o1, o3, o4-mini, gpt-4.1+) require max_completion_tokens
    # instead of the deprecated max_tokens. HF/transformers uses max_new_tokens.
    token_kwarg = "max_completion_tokens" if generator.backend == "openai" else "max_new_tokens"
    for attempt in range(max_retries):
        try:
            res = generator(prompt, **{token_kwarg: 2048})
            if not isinstance(res, RawJudgeOutput):
                if isinstance(res, str):
                    res = RawJudgeOutput.model_validate_json(res)
                elif isinstance(res, dict):
                    res = RawJudgeOutput.model_validate(res)
            return res
        except Exception as e:
            if attempt == max_retries - 1:
                logging.error(f"Generation/Parsing failed after {max_retries} attempts: {e}")
                logging.error(traceback.format_exc())
                raise e
            logging.warning(f"Generation failed on attempt {attempt+1}/{max_retries}: {e}. Retrying...")

def safely_get_column(row, col_name, default=""):
    return row[col_name] if col_name in row and pd.notna(row[col_name]) else default

def evaluate_pairwise(generator, row, task_mode: str, save_reasoning: bool, max_retries: int = 3):
    reference = str(safely_get_column(row, "reference_text"))
    baseline = str(safely_get_column(row, "baseline_prediction"))
    adapter = str(safely_get_column(row, "adapter_prediction"))
    question = str(safely_get_column(row, "question"))
    context = str(safely_get_column(row, "context"))
    
    task_type = safely_get_column(row, "task_type", task_mode)
    
    if task_mode != "both" and task_type != task_mode:
        return None
        
    if task_type == "qa":
        template = QA_PROMPT
        format_args = {"reference_text": reference, "question": question, "context": context}
    elif task_type == "asr":
        template = ASR_PROMPT
        format_args = {"reference_text": reference, "context": context}
    else:
        raise ValueError(f"Invalid task_type {task_type}")

    # Pass 1: A=baseline, B=adapter
    prompt_pass1 = template.format(candidate_a=baseline, candidate_b=adapter, **format_args)
    # Pass 2: A=adapter, B=baseline
    prompt_pass2 = template.format(candidate_a=adapter, candidate_b=baseline, **format_args)
    
    try:
        res_pass1 = generate_with_retry(generator, prompt_pass1, max_retries=max_retries)
        res_pass2 = generate_with_retry(generator, prompt_pass2, max_retries=max_retries)
    except Exception as e:
        logging.error(f"Generation/Parsing failed for ID {safely_get_column(row, 'id')} after retries.")
        return None
        
    # Aggregate
    raw_winner_pass1 = res_pass1.winner
    raw_winner_pass2 = res_pass2.winner
    
    # Map back to baseline/adapter
    p1_baseline_win = raw_winner_pass1 == "A"
    p1_adapter_win = raw_winner_pass1 == "B"
    
    p2_adapter_win = raw_winner_pass2 == "A"
    p2_baseline_win = raw_winner_pass2 == "B"
    
    adapter_consistent_win = p1_adapter_win and p2_adapter_win
    baseline_consistent_win = p1_baseline_win and p2_baseline_win
    
    if adapter_consistent_win:
        final_outcome = "adapter_win"
    elif baseline_consistent_win:
        final_outcome = "baseline_win"
    else:
        final_outcome = "tie"
        
    has_inconsistency = (p1_adapter_win and p2_baseline_win) or (p1_baseline_win and p2_adapter_win)
    
    outcome_dict = {
        "id": safely_get_column(row, "id"),
        "task_type": task_type,
        "dataset": safely_get_column(row, "dataset"),
        "raw_winner_pass1": raw_winner_pass1,
        "raw_winner_pass2": raw_winner_pass2,
        "final_outcome": final_outcome,
        "adapter_consistent_win": adapter_consistent_win,
        "baseline_consistent_win": baseline_consistent_win,
        "has_inconsistency": has_inconsistency,
        "wer_baseline": safely_get_column(row, "wer_baseline", None),
        "wer_adapter": safely_get_column(row, "wer_adapter", None),
        
        # Additional fields
        "baseline_intent_score": _map_intent(res_pass1.intent_preserved_A, res_pass2.intent_preserved_B),
        "adapter_intent_score": _map_intent(res_pass1.intent_preserved_B, res_pass2.intent_preserved_A),
        "baseline_critical_error": res_pass1.critical_error_A or res_pass2.critical_error_B,
        "adapter_critical_error": res_pass1.critical_error_B or res_pass2.critical_error_A,
    }
    
    if save_reasoning:
        outcome_dict["reasoning_pass1"] = res_pass1.reasoning
        outcome_dict["reasoning_pass2"] = res_pass2.reasoning
        
    return outcome_dict

def _map_intent(pass1_score: str, pass2_score: str):
    # Take the average of both passes
    m = {"yes": 1.0, "partial": 0.5, "no": 0.0}
    s1 = m.get(pass1_score, 0.0)
    s2 = m.get(pass2_score, 0.0)
    return (s1 + s2) / 2.0

# ==========================================
# Metrics Computation
# ==========================================

def compute_metrics(df: pd.DataFrame):
    total = len(df)
    if total == 0:
        return {}
        
    adapter_wins = df["final_outcome"] == "adapter_win"
    baseline_wins = df["final_outcome"] == "baseline_win"
    ties = df["final_outcome"] == "tie"
    
    total_non_tie = adapter_wins.sum() + baseline_wins.sum()
    
    metrics = {
        "count": total,
        "adapter_win_rate": adapter_wins.sum() / total,
        "baseline_win_rate": baseline_wins.sum() / total,
        "tie_rate": ties.sum() / total,
        
        "adapter_win_rate_non_tie": adapter_wins.sum() / total_non_tie if total_non_tie > 0 else 0,
        "baseline_win_rate_non_tie": baseline_wins.sum() / total_non_tie if total_non_tie > 0 else 0,
        
        "baseline_critical_error_rate": df["baseline_critical_error"].mean() if "baseline_critical_error" in df else 0,
        "adapter_critical_error_rate": df["adapter_critical_error"].mean() if "adapter_critical_error" in df else 0,
        "baseline_intent_score_mean": df["baseline_intent_score"].mean() if "baseline_intent_score" in df else 0,
        "adapter_intent_score_mean": df["adapter_intent_score"].mean() if "adapter_intent_score" in df else 0,
    }
    return metrics

def build_grouped_metrics(df: pd.DataFrame):
    grouped_metrics = {}
    
    if "dataset" in df.columns:
        grouped_metrics["by_dataset"] = {name: compute_metrics(group) for name, group in df.groupby("dataset")}
    if "task_type" in df.columns:
        grouped_metrics["by_task_type"] = {name: compute_metrics(group) for name, group in df.groupby("task_type")}
        
    if "wer_baseline" in df.columns and "wer_adapter" in df.columns:
        # Avoid issues with missing WER (None)
        bins = [-1, 0, 0.1, 0.25, 0.5, 999.0]
        labels = ["0", "(0, 0.1]", "(0.1, 0.25]", "(0.25, 0.5]", ">0.5"]
        df_copy = df.copy()
        
        valid_b_wer = pd.to_numeric(df_copy["wer_baseline"], errors='coerce')
        if not valid_b_wer.isna().all():
            df_copy["b_bin"] = pd.cut(valid_b_wer, bins=bins, labels=labels)
            grouped_metrics["by_wer_baseline"] = {str(name): compute_metrics(group) for name, group in df_copy.groupby("b_bin")}
            
    return grouped_metrics

# ==========================================
# Hierarchical Difficulty Sampling
# ==========================================

def hierarchical_difficulty_sampling(df: pd.DataFrame, quotas_str: str, seed: int, stratify_col: str = None):
    # Parse quotas (e.g. "low:20,medium:20,high:10")
    quotas = {}
    for part in quotas_str.split(","):
        k, v = part.split(":")
        quotas[k.strip().lower()] = int(v.strip())
        
    required_cols = ["wer_baseline", "wer_adapter"]
    if stratify_col:
        required_cols.append(stratify_col)
        
    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Missing required column {col} for difficulty sampling. Returning full dataframe.")
            return df

    # Calculate avg_wer & delta_class
    df = df.dropna(subset=required_cols).copy()
    
    if not stratify_col:
        stratify_col = "_dummy_group"
        df[stratify_col] = "all"
        
    df["avg_wer"] = (df["wer_baseline"] + df["wer_adapter"]) / 2.0
    
    def get_delta_class(row):
        if row["wer_adapter"] < row["wer_baseline"]:
            return "adapter_better"
        elif row["wer_baseline"] < row["wer_adapter"]:
            return "baseline_better"
        else:
            return "tie"
    df["delta_class"] = df.apply(get_delta_class, axis=1)
    
    sampled_dfs = []
    
    for group_name, dataset_group in df.groupby(stratify_col):
        dataset_group = dataset_group.copy()
        if len(dataset_group) < 3:
            sampled_dfs.append(dataset_group)
            continue
            
        try:
            # Use qcut to get percentiles, drop duplicates if bins collapse
            # First, check how many unique values there are
            unique_vals = dataset_group["avg_wer"].nunique()
            if unique_vals >= 3:
                dataset_group["difficulty_bin"] = pd.qcut(dataset_group["avg_wer"], q=3, labels=["low", "medium", "high"], duplicates='drop')
            else:
                dataset_group["difficulty_bin"] = "medium"
        except Exception:
            dataset_group["difficulty_bin"] = "medium"
            
        # Map remaining bins if any dropped (e.g. ['low', 'medium'] generated instead of 3)
        if "difficulty_bin" in dataset_group and hasattr(dataset_group["difficulty_bin"], 'cat'):
            cats = list(dataset_group["difficulty_bin"].cat.categories)
            if len(cats) == 2:
                # rename labels to low/high
                dataset_group["difficulty_bin"] = dataset_group["difficulty_bin"].cat.rename_categories(["low", "high"])
            elif len(cats) == 1:
                dataset_group["difficulty_bin"] = dataset_group["difficulty_bin"].cat.rename_categories(["medium"])

        for bin_label, total_quota in quotas.items():
            bin_group = dataset_group[dataset_group["difficulty_bin"] == bin_label]
            if len(bin_group) == 0:
                continue
                
            if len(bin_group) <= total_quota:
                sampled_dfs.append(bin_group)
                continue
                
            # Perform diversity sampling inside the bin
            avail = {
                "adapter_better": bin_group[bin_group["delta_class"] == "adapter_better"],
                "baseline_better": bin_group[bin_group["delta_class"] == "baseline_better"],
                "tie": bin_group[bin_group["delta_class"] == "tie"]
            }
            
            targets = {"adapter_better": total_quota // 3, "baseline_better": total_quota // 3, "tie": total_quota // 3}
            remainder = total_quota % 3
            for k in list(targets.keys())[:remainder]:
                targets[k] += 1
                
            # Overflow deficit
            deficit = 0
            for k in targets.keys():
                if len(avail[k]) < targets[k]:
                    deficit += (targets[k] - len(avail[k]))
                    targets[k] = len(avail[k])
                    
            while deficit > 0:
                redistributed = False
                for k in targets.keys():
                    if deficit > 0 and len(avail[k]) > targets[k]:
                        targets[k] += 1
                        deficit -= 1
                        redistributed = True
                if not redistributed:
                    break
                    
            for k in targets.keys():
                if targets[k] > 0:
                    sampled_dfs.append(avail[k].sample(n=targets[k], random_state=seed))

    final_df = pd.concat(sampled_dfs).reset_index(drop=True)
    # Remove temporary columns
    return final_df.drop(columns=["avg_wer", "delta_class", "difficulty_bin", "_dummy_group"], errors="ignore")

# ==========================================
# Main CLI
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="LLM-as-a-Judge Evaluation Script with Outlines + Pydantic")
    parser.add_argument("--input_path", type=str, required=True, help="Input CSV/Parquet file")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--backend", type=str, choices=["openai", "hf"], required=True)
    parser.add_argument("--judge_model_name", type=str, required=True)
    parser.add_argument("--task_mode", type=str, choices=["asr", "qa", "both"], default="both")
    parser.add_argument("--sample_size", type=int, default=None)
    parser.add_argument("--hierarchical_quotas", type=str, default=None, help="Quotas for hierarchical sampling e.g. 'low:20,medium:20,high:10'")
    parser.add_argument("--stratify_by", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--filter_nonzero_wer", action="store_true")
    parser.add_argument("--wer_column", type=str, default="wer_baseline")
    parser.add_argument("--save_reasoning", action="store_true")
    parser.add_argument("--max_retries", type=int, default=3, help="Maximum number of retries for generation failures.")

    args = parser.parse_args()

    # Data loading
    if args.input_path.endswith('.csv'):
         df = pd.read_csv(args.input_path)
    elif args.input_path.endswith('.parquet'):
         df = pd.read_parquet(args.input_path)
    else:
         raise ValueError("Unsupported file format. Use CSV or Parquet.")
         
    print(f"Loaded {len(df)} rows from {args.input_path}")
    
    if args.filter_nonzero_wer:
        if "wer_baseline" in df.columns and "wer_adapter" in df.columns:
            # Exclude rows where BOTH are exactly 0
            df = df[~((df["wer_baseline"] == 0) & (df["wer_adapter"] == 0))]
            print(f"Filtered down to {len(df)} rows where at least one WER is non-zero")
        # elif args.wer_column in df.columns:
        #     df = df[df[args.wer_column] > 0]
        #     print(f"Filtered down to {len(df)} rows with non-zero WER on {args.wer_column}")
        else:
            print("Warning: WER columns not found, skipping filter.")
            
    if args.hierarchical_quotas:
        df = hierarchical_difficulty_sampling(df, quotas_str=args.hierarchical_quotas, seed=args.seed, stratify_col=args.stratify_by)
        print(f"Hierarchical sampling applied. Sampled {len(df)} rows.")
    elif args.sample_size:
        if args.stratify_by and args.stratify_by in df.columns:
            df = df.groupby(args.stratify_by, group_keys=False).apply(lambda x: x.sample(min(len(x), args.sample_size), random_state=args.seed))
        else:
            df = df.sample(min(len(df), args.sample_size), random_state=args.seed)
        print(f"Sampled {len(df)} rows.")
        
    print("Initializing model...")
    generator = setup_outlines_model(args.backend, args.judge_model_name)
    
    print("Running evaluation...")
    results = []
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        outcome = evaluate_pairwise(generator, row, args.task_mode, args.save_reasoning, args.max_retries)
        if outcome:
            results.append(outcome)
            
    out_df = pd.DataFrame(results)
    
    # Save raw outputs
    os.makedirs(args.output_dir, exist_ok=True)
    out_df.to_csv(os.path.join(args.output_dir, "raw_judgments.csv"), index=False)
    
    # Compute and save metrics
    metrics = {
        "overall": compute_metrics(out_df),
        "stratified": build_grouped_metrics(out_df)
    }
    
    with open(os.path.join(args.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Saved results to {args.output_dir}")

if __name__ == "__main__":
    main()

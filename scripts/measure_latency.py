import argparse
import logging
import time
from typing import List, Optional

import numpy as np
import torch
import yaml

import data as datasets
from inference import model_inference

def measure_latency(
    model_path: str,
    use_context_adapter: bool,
    eval_set: str,
    num_warmup: int = 5,
    max_samples: int = 20,
    random_sample: bool = False,
    seed: int = 42,
    streaming: bool = True,
    max_new_tokens: int = 128,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    data_type: str = "bfloat16",
):
    logging.info(f"Loading model from {model_path} with use_context_adapter={use_context_adapter}...")
    
    # Initialize ModelInference. This will handle model loading and device placement.
    inference = model_inference.ModelInference(
        model_path,
        device=device,
        data_type=data_type,
        use_context_adapter=use_context_adapter,
    )

    logging.info(f"Loading dataset {eval_set} (streaming={streaming})...")
    dataset_args = datasets.EvalDatasetArgs(max_samples=-1, streaming=streaming)
    dataset = datasets.create_dataset(eval_set, dataset_args)
    
    if random_sample:
        logging.info(f"Picking {max_samples} random samples from the dataset...")
        dataset = datasets.GlobalRandomSample(dataset, max_samples, seed=seed)
    elif max_samples != -1:
        dataset = datasets.Range(dataset, max_samples)

    samples = list(dataset)
    if not samples:
        raise ValueError("No samples found in the dataset.")

    # Warmup
    logging.info(f"Warming up with {num_warmup} iterations...")
    warmup_sample = samples[0]
    for i in range(num_warmup):
        _ = inference.infer(warmup_sample, max_tokens=max_new_tokens)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # Timed runs
    logging.info(f"Starting latency measurement over {len(samples)} real samples...")
    latencies = []
    
    for i, sample in enumerate(samples):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start_time = time.perf_counter()
        _ = inference.infer(sample, max_tokens=max_new_tokens)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            
        end_time = time.perf_counter()
        latency = (end_time - start_time) * 1000
        latencies.append(latency)
        
        logging.info(f"Sample {i+1}/{len(samples)}: {latency:.2f} ms")

    # Statistics calculation
    mean_lat = np.mean(latencies)
    median_lat = np.median(latencies)
    min_lat = np.min(latencies)
    max_lat = np.max(latencies)
    std_lat = np.std(latencies)

    results = {
        "model_path": model_path,
        "use_context_adapter": use_context_adapter,
        "eval_set": eval_set,
        "num_samples": len(samples),
        "random_sample": random_sample,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "mean_latency_ms": float(mean_lat),
        "median_latency_ms": float(median_lat),
        "min_latency_ms": float(min_lat),
        "max_latency_ms": float(max_lat),
        "std_latency_ms": float(std_lat),
        "all_latencies_ms": [float(l) for l in latencies]
    }

    print("\n" + "="*40)
    print("       INFERENCE LATENCY REPORT       ")
    print("="*40)
    print(f"Model Path:         {model_path}")
    print(f"Context Adapter:    {use_context_adapter}")
    print(f"Dataset:            {eval_set}")
    print(f"Number of Samples:  {len(samples)}")
    print(f"Random Sampling:    {random_sample} (seed: {seed})")
    print(f"Max New Tokens:     {max_new_tokens}")
    print("-" * 40)
    print(f"Mean Latency:       {mean_lat:,.2f} ms")
    print(f"Median Latency:     {median_lat:,.2f} ms")
    print(f"Min Latency:        {min_lat:,.2f} ms")
    print(f"Max Latency:        {max_lat:,.2f} ms")
    print(f"Std Deviation:      {std_lat:,.2f} ms")
    print("="*40 + "\n")

    # Save to JSON
    import json
    import os
    
    if os.path.isfile(model_path):
        output_dir = os.path.dirname(model_path)
    else:
        output_dir = model_path
        
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "latency_results.json")
    
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logging.info(f"Results saved to {json_path}")

def main():
    parser = argparse.ArgumentParser(description="Measure end-to-end inference latency using real data.")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the YAML configuration file.")
    args = parser.parse_args()

    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    measure_latency(
        model_path=config["model_path"],
        use_context_adapter=config.get("use_context_adapter", False),
        eval_set=config["eval_set"],
        num_warmup=config.get("num_warmup", 5),
        max_samples=config.get("max_samples", 20),
        random_sample=config.get("random_sample", False),
        seed=config.get("seed", 42),
        streaming=config.get("streaming", True),
        max_new_tokens=config.get("max_new_tokens", 128),
    )

if __name__ == "__main__":
    main()


import argparse
import json
import logging
import random
import copy
import yaml
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import torch
import datasets
import librosa
import soundfile as sf
from tqdm import tqdm

from ultravox.data import data_sample
from ultravox import data
from ultravox.inference import ultravox_infer
from ultravox.evaluation import string_metrics
from ultravox.evaluation import eval_types

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Default subset of MUSAN to use (contains noise/non-speech audio)
DEFAULT_MUSAN_SUBSET = "noise"

def set_seed(seed: int):
    """Sets random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_config(config_path: str) -> Dict[str, Any]:
    """Loads YAML configuration file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def load_musan_noise(musan_path: str, subset: str, num_files: int, seed: int) -> List[Path]:
    """
    Loads noise files from a local MUSAN directory.
    Assumes structure: musan_path/subset/.../*.wav
    """
    musan_dir = Path(musan_path) / subset
    if not musan_dir.exists():
        raise FileNotFoundError(f"MUSAN subset directory not found: {musan_dir}")
    
    all_files = list(musan_dir.rglob("*.wav"))
    if not all_files:
        raise FileNotFoundError(f"No .wav files found in {musan_dir}")
    
    logging.info(f"Found {len(all_files)} noise files in {musan_dir}")
    
    rng = random.Random(seed)
    selected_files = rng.sample(all_files, min(len(all_files), num_files))
    return selected_files


def evaluate_robustness(config: Dict[str, Any]):
    """
    Main evaluation logic.
    """
    # Setup
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    seed = config.get('seed', 42)
    set_seed(seed)
    
    # Load Data
    logging.info("Loading MUSAN noise files...")
    musan_config = config['noise']
    noise_files = load_musan_noise(
        musan_config['musan_path'], 
        musan_config.get('musan_subset', DEFAULT_MUSAN_SUBSET),
        musan_config['num_noise_files'],
        seed
    )
    
    logging.info(f"Selected {len(noise_files)} noise files.")

    logging.info(f"Selected {len(noise_files)} noise files.")

    # Parse eval_sets from config
    eval_sets = config.get('eval_sets', [])

    models = config['model_path']
    if isinstance(models, str):
        models = [models]
    
    eval_args = config.get('eval_dataset_args', {})
    
    # snr_levels is now under the noise config
    snr_levels = musan_config.get('snr_levels', [0, 5, 10, 15, 20])
    global_max_samples = eval_args.get('max_samples')
    
    detailed_results = []

    for dataset_cfg in eval_sets:
        dataset_name = dataset_cfg['name']
        logging.info(f"Loading dataset from registry: {dataset_name}")
        
        dataset_args = data.EvalDatasetArgs(
            split=data.DatasetSplit.TEST # Default
        )
        
        dataset = data.create_dataset(
            dataset_name, 
            dataset_args,
            verbose=True
        )
        
        if global_max_samples:
            dataset = data.Range(dataset, global_max_samples)
        
        for model_path in models:
            logging.info(f"Initializing model: {model_path} for dataset: {dataset_name}")
            inference_engine = ultravox_infer.UltravoxInference(
                model_path=model_path,
                use_context_adapter=config.get("use_context_adapter")
            )
            
            for sample_idx, sample in enumerate(tqdm(dataset, total=global_max_samples if global_max_samples else None, desc=f"Eval {model_path} on {dataset_name}")):
                try:
                    # Setup audio
                    if sample.audio is None:
                        logging.warning(f"Sample {sample_idx} has no audio. Skipping.")
                        continue
                        
                    audio_array = sample.audio
                    # Dataset yields audio at standard sample rate
                    
                    # Get reference text by popping the last message (assistant target), matching eval.py logic
                    messages = copy.deepcopy(sample.messages)
                    if not messages:
                        logging.warning(f"Sample {sample_idx} has no messages. Skipping.")
                        continue
                    
                    target_msg = messages.pop()
                    if target_msg['role'] != 'assistant':
                        logging.warning(f"Sample {sample_idx} last message role is {target_msg['role']}, expected 'assistant'.")
                    
                    text_ref = target_msg['content']
                    utt_id = f"{dataset_name}_sample_{sample_idx}"
                    
                    # Pick noise file (round robin based on sample_idx)
                    noise_file = noise_files[sample_idx % len(noise_files)]
                    
                    # Load and prepare noise ONCE for this sample
                    noise, sr = sf.read(str(noise_file))
                    if noise.ndim > 1:
                        noise = noise.mean(axis=1)
                    if sr != data_sample.SAMPLE_RATE:
                        noise = librosa.resample(noise, orig_sr=sr, target_sr=data_sample.SAMPLE_RATE, res_type="soxr_hq")
                    noise = noise.astype(np.float32)


                    rng = np.random.RandomState(seed + sample_idx) # seed is global config seed
                    
                    if len(noise) < len(audio_array):
                        repeats = int(np.ceil(len(audio_array) / len(noise)))
                        noise = np.tile(noise, repeats)
                    
                    if len(noise) > len(audio_array):
                        max_start = len(noise) - len(audio_array)
                        start = rng.randint(0, max_start + 1)
                        noise_segment = noise[start : start + len(audio_array)]
                    else:
                        noise_segment = noise[:len(audio_array)]

                    for snr in snr_levels:
                        # Mix using the fixed noise_segment
                        # Inline Mix Logic
                        # Calculate signal power
                        signal_power = np.mean(audio_array**2)
                        
                        # If signal is silent, just return original audio (or noise? standard is usually audio)
                        if signal_power > 0:
                            # Convert SNR from dB to linear scale
                            target_snr_linear = 10 ** (snr / 10)
                            
                            # Calculate desired noise power
                            desired_noise_power = signal_power / target_snr_linear
                            
                            # Calculate current noise segment power
                            current_noise_power = np.mean(noise_segment**2)
                            
                            if current_noise_power > 0:
                                # Scale noise segment
                                scale = np.sqrt(desired_noise_power / current_noise_power)
                                scaled_noise = noise_segment * scale
                                noisy_audio = audio_array + scaled_noise
                            else:
                                # Noise is silent, just use audio
                                noisy_audio = audio_array
                        else:
                            noisy_audio = audio_array
                        
                        # Peak Normalization to prevent clipping
                        max_val = np.abs(noisy_audio).max()
                        if max_val > 1.0:
                            noisy_audio = noisy_audio / max_val * 0.99

                        # Create VoiceSample for inference
                        voice_sample = data_sample.VoiceSample(
                            messages=messages, 
                            audio=noisy_audio, 
                            sample_rate=data_sample.SAMPLE_RATE
                        )
                        
                        # Debug: Save the first sample's mixed audio for manual verification
                        if sample_idx == 0:
                            debug_dir = output_dir / "debug_samples"
                            debug_dir.mkdir(exist_ok=True)
                            debug_path = debug_dir / f"debug_{dataset_name}_{utt_id}_snr{snr}.wav"
                            sf.write(str(debug_path), noisy_audio, data_sample.SAMPLE_RATE)
                            logging.info(f"Saved debug audio to {debug_path}")
    
                        # Inference
                        output = inference_engine.infer_batch([voice_sample])[0]
                        hypothesis = output.text
                        
                        # Calc WER
                        eval_sample = eval_types.Sample(
                            index=sample_idx,
                            question="",
                            transcript=text_ref,
                            expected_answer=text_ref,
                            generated_answer=hypothesis,
                            history=messages
                        )
                        
                        wer_result = string_metrics.wer([eval_sample], {"lang_id": "en"})
                        
                        result_entry = {
                            "dataset": dataset_name,
                            "utterance_id": utt_id,
                            "noise_file": str(noise_file.name),
                            "snr": snr,
                            "model": model_path,
                            "reference": text_ref,
                            "hypothesis": hypothesis,
                            "wer": wer_result.score
                        }
                        detailed_results.append(result_entry)
                        
                except Exception as e:
                    logging.error(f"Error processing sample {sample_idx} in {dataset_name}: {e}")
                    continue

    # Save Detailed Results
    results_path = output_dir / "results.json"
    with open(results_path, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    logging.info(f"Saved detailed results to {results_path}")

    # Aggregate Results
    aggregated = {}
    
    # Structure: dataset -> model -> snr -> avg_wer
    for res in detailed_results:
        d = res.get('dataset', 'unknown')
        m = res['model']
        s = str(res['snr'])
        w = res['wer']
        
        if d not in aggregated:
            aggregated[d] = {}
        if m not in aggregated[d]:
            aggregated[d][m] = {}
        if s not in aggregated[d][m]:
            aggregated[d][m][s] = []
        
        aggregated[d][m][s].append(w)
        
    final_aggregated = {}
    for d, models_data in aggregated.items():
        final_aggregated[d] = {}
        for m, snrs in models_data.items():
            final_aggregated[d][m] = {}
            for s, wers in snrs.items():
                final_aggregated[d][m][s] = float(np.mean(wers))
            
    agg_path = output_dir / "aggregated_results.json"
    with open(agg_path, 'w') as f:
        json.dump(final_aggregated, f, indent=2)
    logging.info(f"Saved aggregated results to {agg_path}")
    
    print("\n=== Aggregated WER Results ===")
    print(json.dumps(final_aggregated, indent=2))

def main():
    parser = argparse.ArgumentParser(description="Run Noise Robustness Evaluation")
    parser.add_argument("--config_path", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    config = load_config(args.config_path)
    evaluate_robustness(config)

if __name__ == "__main__":
    main()

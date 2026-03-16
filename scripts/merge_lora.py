import logging
import os
import sys
import argparse
import torch
import transformers
from model.model import Model

def main():
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Merge LoRA adapters into the base model.")
    parser.add_argument("--model_load_dir", "--input_dir", type=str, required=True, help="Directory containing the model checkpoint and LoRA adapters.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the merged model.")
    args = parser.parse_args()

    # Ensure project root is in path if needed (though imports should work if run from root)
    if os.getcwd() not in sys.path:
        sys.path.append(os.getcwd())

    logger.info(f"Loading model from {args.model_load_dir}...")
    
    # Load model via from_pretrained (this handles ModelConfig and weight loading)
    # We use bfloat16 to match the user's snippet and training defaults
    model = Model.from_pretrained(
        args.model_load_dir,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    
    # Merge adapters
    logger.info("Merging LoRA adapters...")
    model.merge_and_unload()
    
    # Move to CPU for saving
    logger.info("Moving model to CPU...")
    model.to("cpu")
    
    # Save the merged model
    logger.info(f"Saving merged model to {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    
    # Save tokenizer automatically
    try:
        logger.info("Saving tokenizer...")
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            args.model_load_dir, 
            trust_remote_code=True,
        )
        tokenizer.save_pretrained(args.output_dir)
    except Exception as e:
        logger.warning(f"Could not save tokenizer from {args.model_load_dir}: {e}")

    # Save processor/feature extractor automatically
    try:
        logger.info("Saving processor/feature extractor...")
        processor = transformers.AutoProcessor.from_pretrained(
            args.model_load_dir,
            trust_remote_code=True,
        )
        processor.save_pretrained(args.output_dir)
    except Exception as e:
        # Some checkpoints might only have feature_extractor
        try:
            from transformers import AutoFeatureExtractor
            extractor = AutoFeatureExtractor.from_pretrained(
                args.model_load_dir,
                trust_remote_code=True,
            )
            extractor.save_pretrained(args.output_dir)
        except Exception as e2:
            logger.warning(f"Could not save processor or feature extractor: {e} | {e2}")

    logger.info("Merge and save complete.")

if __name__ == "__main__":
    main()

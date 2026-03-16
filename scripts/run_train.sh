#!/bin/bash

# Ensure the script exits on error
set -e

# Get the directory of the script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# Get the project root (one level up from scripts)
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Export PYTHONPATH to include the project root so imports like 'from training import ...' work
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

# Default GPU is 0 if no argument is provided
GPU_ID=${1:-0}

echo "Starting training on GPU $GPU_ID..."
echo "Project Root: $PROJECT_ROOT"
echo "Config: configs/train.yml"

# Run the training script using the config file and restricted to the specified GPU
CUDA_VISIBLE_DEVICES=$GPU_ID poetry run python "$PROJECT_ROOT/training/train.py" --config_path "$PROJECT_ROOT/configs/train.yml"

#!/bin/bash

# Ensure the script exits on error
set -e

# Get the directory of the script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# Get the project root (one level up from scripts)
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Export PYTHONPATH to include the project root
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "Starting evaluation..."
echo "Project Root: $PROJECT_ROOT"
echo "Config: configs/noise_eval_test_config.yaml"

# Run the evaluation script using poetry
# Adjusted to point to evaluation/run_noise_eval.py
poetry run python "$PROJECT_ROOT/evaluation/robustness_testing.py" --config_path "$PROJECT_ROOT/configs/robustness_test_config.yaml"

#!/bin/bash

# Ensure the script exits on error
set -e

# Get the directory of the script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
# Get the project root (one level up from scripts)
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Export PYTHONPATH to include the project root
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "Starting standard evaluation (no noise)..."
echo "Project Root: $PROJECT_ROOT"

# Run the standard evaluation script
poetry run python "$PROJECT_ROOT/evaluation/eval.py" --config_path "$PROJECT_ROOT/configs/eval.yml"

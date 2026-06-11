# Context-Adapter Speech LLM

This repository contains the official implementation of the Context-Adapter Speech LLM, a framework designed to fuse text prompt embeddings natively with audio encoder features for speech language modeling. The manuscript is currently under review.

## Method Description

The core innovation of this repository is the robust integration of contextual (text) prompts directly into the audio pipeline prior to language modeling. Unlike standard multi-modal frameworks that might concatenate modalities at the sequence level, we employ a dedicated **Context Adapter** and a **Gated Feature Fusion** mechanism.

The process operates dynamically:
1. **Context Adaptation**: We extract rich text prompt embeddings and process them through Depth-wise and Point-wise convolutions to localize text features. These are pooled into an attention slot-based mechanism that continuously cross-attends to the dense audio encoded stream.
2. **Gated Feature Fusion**: The resulting pooled context is linearly interpolated and injected into the stacked audio representations. A learned gating mechanism safely gates the context blending (initially favoring native audio representations via a biased sigmoid configuration) and scales the injection over the training trajectory.

## Architecture Overview

Below is the overarching architecture diagram depicting the Context Adapter and Gated Feature Fusion components traversing the model stack.

<p align="center">
  <img src="assets/architecture.png" alt="Model Architecture" style="background-color: white; padding: 20px; border: 2px solid black;" />
  <br>
  <em>Figure 1: Speech–LLM architecture and Context-Adapter. (a) Baseline architecture with projection-
based speech–language alignment. (b) Context-Adapter module added to the baseline to enable context-
aware interaction. (c) Gated Feature Fusion module for adaptive integration of acoustic and contextual
representations</em>
</p>

Key model components included:
* `ContextAdapter`: Fuses text prompts (Query) with Audio representations (Keys/Values).
* `GatedFeatureFusion`: Applies a parameter-efficient learnable gate over the concatenated stacked audio and contextual features, allowing the model to adaptively utilize text instructions for audio representation.

## How to Run the Code

This project relies on `poetry` for robust environment and dependency management.

### Installation
Ensure you have Poetry installed, then install the dependencies from the `pyproject.toml`:
```bash
poetry install
```

### Training
All model training configurations are located in the `configs/` directory. You can start training using the provided Bash wrapper script:
```bash
poetry run bash scripts/run_train.sh
```
*Alternatively, you can run the Python script directly and specify custom configurations:*
```bash
poetry run python training/train.py --config_path configs/train.yml
```

### Evaluation & Inference
To evaluate the model against metrics or run general robustness tests, you can use the respective scripts:
```bash
poetry run bash scripts/run_eval.sh
poetry run bash scripts/run_robustness_test.sh
```

## Citation / Manuscript Reference

This code represents the reference implementation for our upcoming manuscript. If you find this repository or methodology useful in your academic research, please cite our ongoing work:

```bibtex
@article{context-adapter-speech2026,
    title={Context-Adapter Speech LLM: [Insert Full Title Here]},
    author={[eresearcher347]},
    journal={Manuscript under review},
    year={2026}
}
```
> **Note**: This project builds upon an MIT-licensed open-source framework originally developed by [Fixie.ai (Ultravox)](https://github.com/fixie-ai/ultravox).

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.


# Run over OpenAI
```
poetry run python evaluation/llm_judge.py \
    --input_path dummy_data.csv \
    --output_dir output/llm_judge_openai \
    --backend openai \
    --judge_model_name "gpt-4o-mini" \
    --task_mode both 
```
# Run a local filtered-evaluation
```
CUDA_VISIBLE_DEVICES=1 poetry run python evaluation/llm_judge.py \
    --input_path output/prepreocessed_data_for_judge_llm.csv \
    --output_dir output/llm_judge_hf_filtered_5_nonzerower_nnewprompt_gemma-4-E4B-it \
    --backend hf \
    --judge_model_name "google/gemma-4-E4B-it" \
    --task_mode asr \
    --filter_nonzero_wer \
    --save_reasoning \
    --hierarchical_quotas "low:20,medium:20,high:10" \
    --stratify_by dataset 
```


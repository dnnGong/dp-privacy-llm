# DP Privacy LLM

Differentially private LoRA fine-tuning for a small open LLM, with privacy-utility evaluation and attack probes.

This project provides a GitHub-ready implementation of privacy-aware LLM fine-tuning. It fine-tunes `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on a medical dialogue dataset with LoRA/QLoRA, adds DP-SGD-style clipping and Gaussian noise to trainable adapter gradients, and compares model utility against privacy leakage indicators.

## Highlights

- 4-bit QLoRA fine-tuning with Hugging Face Transformers, PEFT, and bitsandbytes
- Differential privacy training loop over LoRA parameters
- RDP privacy accounting with Opacus
- Validation perplexity for utility measurement
- Membership inference attack probe using loss separation
- Verbatim extraction probe using prompt-prefix generation
- Config-driven experiments for no-DP, low-noise, medium-noise, and high-noise runs

## Recommended GitHub Repository Name

Use:

```text
dp-privacy-llm
```

It is short, readable, and clearly signals the project: differential privacy methods for privacy-aware LLM fine-tuning and evaluation.

## Project Structure

```text
dp-privacy-llm/
├── configs/
│   └── tinyllama_medical.yaml
├── src/
│   └── dp_lora_privacy/
│       ├── __init__.py
│       ├── attacks.py
│       ├── config.py
│       ├── data.py
│       ├── dp.py
│       ├── train.py
│       └── utils.py
├── scripts/
│   └── run_experiment.py
├── notebooks/
│   ├── DP_LoRA.ipynb
│   └── README.md
├── results/
│   └── sample_results.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

Install dependencies in a GPU environment:

```bash
pip install -r requirements.txt
```

Run the default experiment suite:

```bash
python scripts/run_experiment.py --config configs/tinyllama_medical.yaml
```

For a fast smoke test, reduce `num_train_samples`, `epochs`, and `max_length` in the config.

## What The Experiment Measures

The script trains several configurations:

| Configuration | DP? | Noise multiplier |
| --- | --- | --- |
| Standard LoRA | No | 0.0 |
| Weak Privacy | Yes | 0.3 |
| Medium Privacy | Yes | 0.8 |
| Strong Privacy | Yes | 1.5 |

For each run it reports:

- `epsilon`: RDP accountant privacy budget at the configured `delta`
- `perplexity`: validation-set perplexity, lower is better
- `mia_auc`: membership inference attack AUC, closer to `0.5` is safer
- `extraction_rate`: rough verbatim overlap score for one training sample, lower is safer

## Notes

- This project is designed for research and educational demonstration, not production privacy certification.
- The DP loop clips and noises gradients for trainable LoRA parameters. Full production-grade DP training should use carefully validated privacy libraries and sampling assumptions.
- Large model artifacts, adapter checkpoints, datasets, and local cache files are intentionally ignored by Git.

## Notebook

The cleaned exploratory notebook is included inside this repository:

```text
notebooks/DP_LoRA.ipynb
```

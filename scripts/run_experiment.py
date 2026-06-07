from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_ROOT))

from dp_lora_privacy.config import load_config
from dp_lora_privacy.train import ExperimentResult, run_suite
from dp_lora_privacy.utils import format_metric


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run differentially private LLM fine-tuning experiments.")
    parser.add_argument(
        "--config",
        default="configs/tinyllama_medical.yaml",
        help="Path to a YAML experiment config.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional CSV output path for experiment metrics.",
    )
    return parser.parse_args()


def print_markdown_table(results: list[ExperimentResult]) -> None:
    print("\n| configuration | dp | noise_multiplier | epsilon | perplexity | mia_auc | extraction_rate |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for result in results:
        print(
            f"| {result.configuration} "
            f"| {result.use_dp} "
            f"| {result.noise_multiplier:.2f} "
            f"| {format_metric(result.epsilon)} "
            f"| {result.perplexity:.4f} "
            f"| {result.mia_auc:.4f} "
            f"| {result.extraction_rate:.4f} |"
        )


def write_csv(path: str | Path, results: list[ExperimentResult]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "configuration",
                "use_dp",
                "noise_multiplier",
                "epsilon",
                "perplexity",
                "mia_auc",
                "extraction_rate",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(result.__dict__)


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    config = load_config(config_path)
    results = run_suite(config)
    print_markdown_table(results)

    if args.output:
        write_csv(args.output, results)
        print(f"\nSaved metrics to {args.output}")


if __name__ == "__main__":
    main()

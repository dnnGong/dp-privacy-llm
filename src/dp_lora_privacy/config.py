from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    use_dp: bool
    noise_multiplier: float


@dataclass(frozen=True)
class LoraConfigData:
    r: int
    alpha: int
    dropout: float
    target_modules: list[str]


@dataclass(frozen=True)
class QuantizationConfigData:
    load_in_4bit: bool
    quant_type: str
    use_double_quant: bool


@dataclass(frozen=True)
class ProjectConfig:
    seed: int
    model_id: str
    dataset_id: str
    dataset_split: str
    num_train_samples: int
    num_val_samples: int
    num_attack_non_member_samples: int
    max_length: int
    batch_size: int
    epochs: int
    learning_rate: float
    max_grad_norm: float
    delta: float
    lora: LoraConfigData
    quantization: QuantizationConfigData
    experiments: list[ExperimentConfig]


def load_config(path: str | Path) -> ProjectConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = yaml.safe_load(handle)

    return ProjectConfig(
        seed=int(raw["seed"]),
        model_id=str(raw["model_id"]),
        dataset_id=str(raw["dataset_id"]),
        dataset_split=str(raw.get("dataset_split", "train")),
        num_train_samples=int(raw["num_train_samples"]),
        num_val_samples=int(raw["num_val_samples"]),
        num_attack_non_member_samples=int(raw["num_attack_non_member_samples"]),
        max_length=int(raw["max_length"]),
        batch_size=int(raw["batch_size"]),
        epochs=int(raw["epochs"]),
        learning_rate=float(raw["learning_rate"]),
        max_grad_norm=float(raw["max_grad_norm"]),
        delta=float(raw["delta"]),
        lora=LoraConfigData(
            r=int(raw["lora"]["r"]),
            alpha=int(raw["lora"]["alpha"]),
            dropout=float(raw["lora"]["dropout"]),
            target_modules=list(raw["lora"]["target_modules"]),
        ),
        quantization=QuantizationConfigData(
            load_in_4bit=bool(raw["quantization"]["load_in_4bit"]),
            quant_type=str(raw["quantization"]["quant_type"]),
            use_double_quant=bool(raw["quantization"]["use_double_quant"]),
        ),
        experiments=[
            ExperimentConfig(
                name=str(item["name"]),
                use_dp=bool(item["use_dp"]),
                noise_multiplier=float(item["noise_multiplier"]),
            )
            for item in raw["experiments"]
        ],
    )


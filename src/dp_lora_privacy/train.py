from __future__ import annotations

from dataclasses import dataclass

import torch
from opacus.accountants import create_accountant
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .attacks import evaluate_extraction_rate, evaluate_mia_auc, evaluate_perplexity
from .config import ExperimentConfig, ProjectConfig
from .data import build_dataloaders
from .dp import clip_and_noise_per_sample_grads
from .utils import get_device, seed_everything


@dataclass(frozen=True)
class ExperimentResult:
    configuration: str
    use_dp: bool
    noise_multiplier: float
    epsilon: float
    perplexity: float
    mia_auc: float
    extraction_rate: float


def build_tokenizer(model_id: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_model(config: ProjectConfig) -> torch.nn.Module:
    quant_config = BitsAndBytesConfig(
        load_in_4bit=config.quantization.load_in_4bit,
        bnb_4bit_quant_type=config.quantization.quant_type,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=config.quantization.use_double_quant,
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        target_modules=config.lora.target_modules,
        lora_dropout=config.lora.dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora_config)


def train_one_experiment(
    config: ProjectConfig,
    experiment: ExperimentConfig,
) -> ExperimentResult:
    seed_everything(config.seed)
    device = get_device()
    tokenizer = build_tokenizer(config.model_id)
    data = build_dataloaders(config, tokenizer)

    model = build_model(config)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.train()

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate)
    accountant = create_accountant(mechanism="rdp")
    sample_rate = config.batch_size / data.train_size

    for epoch in range(config.epochs):
        model.train()
        running_loss = 0.0
        steps = 0

        for batch in data.train_loader:
            if experiment.use_dp:
                loss = clip_and_noise_per_sample_grads(
                    model=model,
                    batch=batch,
                    trainable_params=trainable_params,
                    max_grad_norm=config.max_grad_norm,
                    noise_multiplier=experiment.noise_multiplier,
                    device=device,
                )
                optimizer.step()
                accountant.history.append((experiment.noise_multiplier, sample_rate, 1))
            else:
                optimizer.zero_grad()
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                loss = float(outputs.loss.detach().cpu())
                outputs.loss.backward()
                optimizer.step()

            running_loss += loss
            steps += 1

        avg_loss = running_loss / max(steps, 1)
        print(f"[{experiment.name}] epoch {epoch + 1}/{config.epochs} train_loss={avg_loss:.4f}")

    epsilon = (
        accountant.get_epsilon(delta=config.delta)
        if experiment.use_dp
        else float("inf")
    )
    perplexity = evaluate_perplexity(model, data.val_loader, device)
    mia_auc = evaluate_mia_auc(model, data.train_loader, data.non_member_loader, device)
    extraction_target = data.train_formatted[0]["text"]
    extraction_rate = evaluate_extraction_rate(
        model=model,
        tokenizer=tokenizer,
        sample_text=extraction_target,
        max_length=config.max_length,
        device=device,
    )

    return ExperimentResult(
        configuration=experiment.name,
        use_dp=experiment.use_dp,
        noise_multiplier=experiment.noise_multiplier,
        epsilon=float(epsilon),
        perplexity=float(perplexity),
        mia_auc=float(mia_auc),
        extraction_rate=float(extraction_rate),
    )


def run_suite(config: ProjectConfig) -> list[ExperimentResult]:
    results = []
    for experiment in config.experiments:
        print(f"\n=== Running {experiment.name} ===")
        result = train_one_experiment(config, experiment)
        results.append(result)
        print(
            f"epsilon={result.epsilon:.4f} "
            f"perplexity={result.perplexity:.4f} "
            f"mia_auc={result.mia_auc:.4f} "
            f"extraction_rate={result.extraction_rate:.4f}"
        )
    return results


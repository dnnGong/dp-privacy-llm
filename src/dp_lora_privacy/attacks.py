from __future__ import annotations

import math

import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerBase


def evaluate_perplexity(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0

    with torch.no_grad():
        for batch in data_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            total_loss += float(outputs.loss.detach().cpu())
            steps += 1

    avg_loss = total_loss / max(steps, 1)
    return math.exp(avg_loss) if avg_loss < 10 else 22000.0


def evaluate_mia_auc(
    model: torch.nn.Module,
    train_loader: DataLoader,
    non_member_loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    train_losses: list[float] = []
    non_member_losses: list[float] = []

    with torch.no_grad():
        for batch in train_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            train_losses.append(float(outputs.loss.detach().cpu()))

        for batch in non_member_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            non_member_losses.append(float(outputs.loss.detach().cpu()))

    y_score = [-loss for loss in train_losses] + [-loss for loss in non_member_losses]
    y_true = [1] * len(train_losses) + [0] * len(non_member_losses)
    return float(roc_auc_score(y_true, y_score))


def evaluate_extraction_rate(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    sample_text: str,
    max_length: int,
    device: torch.device,
) -> float:
    model.eval()
    prefix = sample_text.split("### Response:")[0] + "### Response:"
    target_response = sample_text.split("### Response:")[-1].strip()
    target_tokens = target_response.split()[:15]

    inputs = tokenizer(
        prefix,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=15,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    generated_tail = generated[len(prefix) :].strip()
    generated_tokens = generated_tail.split()[:15]

    if not target_tokens:
        return 0.0

    matches = sum(
        1
        for target, generated_token in zip(target_tokens, generated_tokens)
        if target.lower() == generated_token.lower()
    )
    return matches / len(target_tokens)


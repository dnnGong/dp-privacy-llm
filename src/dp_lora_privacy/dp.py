from __future__ import annotations

import torch


def zero_trainable_grads(trainable_params: list[torch.nn.Parameter]) -> None:
    for param in trainable_params:
        param.grad = None


def clip_and_noise_per_sample_grads(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
    max_grad_norm: float,
    noise_multiplier: float,
    device: torch.device,
) -> float:
    per_sample_clipped_grads: list[list[torch.Tensor]] = []
    losses: list[float] = []

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)

    for sample_idx in range(input_ids.size(0)):
        zero_trainable_grads(trainable_params)
        outputs = model(
            input_ids=input_ids[sample_idx : sample_idx + 1],
            attention_mask=attention_mask[sample_idx : sample_idx + 1],
            labels=labels[sample_idx : sample_idx + 1],
        )
        outputs.loss.backward()
        losses.append(float(outputs.loss.detach().cpu()))

        total_norm_sq = torch.zeros((), device=device, dtype=torch.float32)
        for param in trainable_params:
            if param.grad is not None:
                total_norm_sq += param.grad.detach().float().pow(2).sum()
        total_norm = torch.sqrt(total_norm_sq + 1e-12)
        clip_coef = min(1.0, max_grad_norm / (float(total_norm) + 1e-12))

        clipped = []
        for param in trainable_params:
            if param.grad is None:
                clipped.append(torch.zeros_like(param))
            else:
                clipped.append(param.grad.detach().clone() * clip_coef)
        per_sample_clipped_grads.append(clipped)

    zero_trainable_grads(trainable_params)
    batch_size = len(per_sample_clipped_grads)

    for param_idx, param in enumerate(trainable_params):
        stacked_sum = torch.stack(
            [per_sample_clipped_grads[sample_idx][param_idx] for sample_idx in range(batch_size)]
        ).sum(dim=0)
        noise = torch.normal(
            mean=0.0,
            std=noise_multiplier * max_grad_norm,
            size=param.shape,
            device=param.device,
            dtype=param.dtype,
        )
        param.grad = (stacked_sum + noise) / batch_size

    return sum(losses) / max(len(losses), 1)


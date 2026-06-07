from __future__ import annotations

from dataclasses import dataclass

from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase

from .config import ProjectConfig


@dataclass(frozen=True)
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    non_member_loader: DataLoader
    train_formatted: Dataset
    train_size: int


def format_prompts(examples: dict[str, list[str]]) -> dict[str, list[str]]:
    texts = []
    for instruction, output in zip(examples["instruction"], examples["output"]):
        texts.append(
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Response:\n"
            f"{output}"
        )
    return {"text": texts}


def tokenize_dataset(dataset: Dataset, tokenizer: PreTrainedTokenizerBase, max_length: int) -> Dataset:
    def tokenize_fn(examples: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])
    return tokenized


def build_dataloaders(config: ProjectConfig, tokenizer: PreTrainedTokenizerBase) -> DataBundle:
    total = (
        config.num_train_samples
        + config.num_val_samples
        + config.num_attack_non_member_samples
    )
    raw = load_dataset(config.dataset_id, split=f"{config.dataset_split}[:{total}]")

    train_raw = raw.select(range(0, config.num_train_samples))
    val_start = config.num_train_samples
    val_end = val_start + config.num_val_samples
    non_member_end = val_end + config.num_attack_non_member_samples

    val_raw = raw.select(range(val_start, val_end))
    non_member_raw = raw.select(range(val_end, non_member_end))

    train_formatted = train_raw.map(format_prompts, batched=True)
    val_formatted = val_raw.map(format_prompts, batched=True)
    non_member_formatted = non_member_raw.map(format_prompts, batched=True)

    train_tok = tokenize_dataset(train_formatted, tokenizer, config.max_length)
    val_tok = tokenize_dataset(val_formatted, tokenizer, config.max_length)
    non_member_tok = tokenize_dataset(non_member_formatted, tokenizer, config.max_length)

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    return DataBundle(
        train_loader=DataLoader(
            train_tok,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collator,
        ),
        val_loader=DataLoader(
            val_tok,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collator,
        ),
        non_member_loader=DataLoader(
            non_member_tok,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collator,
        ),
        train_formatted=train_formatted,
        train_size=len(train_tok),
    )


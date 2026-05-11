import os

from datasets import load_dataset
from transformers.data.data_collator import DataCollatorWithPadding


def prepare_dataset(dataset, tokenizer):
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer, padding="max_length")

    def preprocess_fn(examples):
        tokens = tokenizer(examples["text"], truncation=True)
        return tokens
    ds = load_dataset(dataset)
    ds = ds.map(preprocess_fn, num_proc=os.cpu_count())
    ds = ds.select_columns(["input_ids", "attention_mask", "label"])
    ds = ds.map(collate_fn, batched=True, num_proc=os.cpu_count())
    ds = ds.with_format("jax")

    train_loader = ds["train"]
    val_loader = ds["test"]
    return train_loader, val_loader
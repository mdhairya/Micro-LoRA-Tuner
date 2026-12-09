"""Dataset preparation helpers."""

import os

from datasets import load_dataset
from transformers import PreTrainedTokenizer


def prepare_chat_dataset(
    dataset_id: str,
    tokenizer: PreTrainedTokenizer,
    split: str = "train",
    num_proc: int | None = None,
):
    """Load a chat dataset and render messages with the tokenizer's template.

    ``num_proc`` is bounded by default to keep a local run from spawning one
    worker per logical CPU. Pass ``num_proc=1`` for the most conservative run.
    """
    print(f"Loading dataset: {dataset_id}")
    dataset = load_dataset(dataset_id, split=split)

    def format_chat_template(example):
        example["text"] = tokenizer.apply_chat_template(
            example["messages"], tokenize=False
        )
        return example

    workers = num_proc if num_proc is not None else min(4, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("num_proc must be at least 1")
    return dataset.map(format_chat_template, num_proc=workers)

"""Shared PEFT and quantization configuration."""

import torch
from peft import LoraConfig
from transformers import BitsAndBytesConfig


def get_quantization_config() -> BitsAndBytesConfig:
    """Return the repository's 4-bit NF4 training configuration."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def get_lora_config(r: int = 16, alpha: int = 32) -> LoraConfig:
    """Return LoRA settings targeting attention and MLP projections."""
    if r <= 0:
        raise ValueError("LoRA rank r must be positive")
    if alpha <= 0:
        raise ValueError("LoRA alpha must be positive")

    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

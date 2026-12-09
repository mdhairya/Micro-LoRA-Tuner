# Micro-LoRA-Tuner

A compact QLoRA supervised fine-tuning workflow for causal language models. It combines 4-bit NF4 quantization with LoRA adapters so a small instruction model can be adapted on constrained hardware.

## What this project provides

- 4-bit NF4 quantization with optional double quantization
- LoRA adapters targeting attention and MLP projection layers
- Chat-template dataset formatting through the tokenizer supplied by the base model
- Separate training and adapter-export scripts
- Installable shared helpers in the `micro_lora` package

## Requirements

This workflow is intended for a machine with a CUDA-capable GPU and a compatible `bitsandbytes` installation. Training downloads the selected model and dataset from Hugging Face, so disk space, network access, and model licensing requirements apply.

## Installation

```bash
git clone https://github.com/mdhairya/Micro-LoRA-Tuner.git
cd Micro-LoRA-Tuner
python -m venv .venv

# Windows
.venv\\Scripts\\activate

# macOS/Linux
source .venv/bin/activate

python -m pip install -e ".[dev]"
```

## Train an adapter

```bash
python train_sft.py \
  --model_id Qwen/Qwen2.5-0.5B-Instruct \
  --dataset_id philschmid/dolly-15k-oai-style \
  --output_dir ./tuned-model-lora
```

The scripts use the model's native chat template and save the adapter under `final_adapter` within the output directory. Confirm the base model and dataset licenses before using them.

## Export a standalone model

After training, merge the adapter into the base model:

```bash
python export.py \
  --base_model Qwen/Qwen2.5-0.5B-Instruct \
  --adapter_dir ./tuned-model-lora/final_adapter \
  --output_dir ./merged-local-model
```

## Project structure

```text
micro_lora/
├── configs.py       # Shared quantization and LoRA settings
└── data.py          # Dataset loading and chat-template formatting
train_sft.py         # Supervised fine-tuning entry point
train_qlora.py       # Backward-compatible QLoRA entry point
export.py            # Adapter merge and safe-serialization export
tests/               # Configuration and data-helper regression tests
```

## Configuration notes

- The default LoRA rank is `16` and alpha is `32`.
- Dataset preprocessing uses up to four workers by default; pass an explicit `num_proc` when calling `prepare_chat_dataset` to tune this for your machine.
- The training scripts currently use `bf16=True` and `paged_adamw_8bit`; adjust these settings for hardware that does not support them.

## Testing

```bash
python -m pytest -q
```

GitHub Actions runs the same test suite on pushes to `main` and pull requests. The tests validate LoRA configuration parameters and the bounded dataset worker behavior without downloading a model.

## Limitations

- This repository does not include a training dataset, model weights, or a user-facing inference application.
- End-to-end training is hardware-, model-, and dataset-dependent and is not run by CI.
- No license file is currently declared; review licensing before redistributing the project.

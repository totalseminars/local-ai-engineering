# finetune/setup_model.py
# Episode 10.04 — Unsloth Setup: Model + LoRA Adapter
#
# Installation (use a fresh virtual environment)
# pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
# pip install --no-deps trl peft accelerate bitsandbytes
# Or with conda (recommended for CUDA compatibility):
# conda create -n finetuning python=3.11 -y
# conda activate finetuning
# pip install "unsloth[cu121-torch230]" --find-links https://download.pytorch.org/whl/cu121
# pip install trl transformers datasets mlflow

from unsloth import FastLanguageModel
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import Dataset
import json

# ── Step 1: Load the base model with QLoRA ────────────────────────────────
MAX_SEQ_LENGTH = 2048   # Context window during training. Match your data.
DTYPE = None            # None = auto-detect (BF16 on Ampere+, FP16 on older)
LOAD_IN_4BIT = True     # QLoRA: quantize base model to 4-bit

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/Meta-Llama-3.1-8B-Instruct",
    # Other great choices:
    # "unsloth/Qwen2.5-7B-Instruct"
    # "unsloth/mistral-7b-instruct-v0.3"
    # "unsloth/Phi-3.5-mini-instruct"
    # "unsloth/gemma-2-9b-it"
    max_seq_length = MAX_SEQ_LENGTH,
    dtype = DTYPE,
    load_in_4bit = LOAD_IN_4BIT,
)
print(f"Base model loaded: {model.num_parameters():,} parameters")
# → Base model loaded: 8,030,261,248 parameters

# ── Step 2: Add LoRA adapters ─────────────────────────────────────────────
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,                # Rank: start here, increase if underfit
    target_modules = [     # Which attention matrices to adapt
        "q_proj", "k_proj", "v_proj", "o_proj",    # Attention
        "gate_proj", "up_proj", "down_proj",         # MLP (FFN)
    ],
    lora_alpha = 16,       # Scaling: alpha/r = 1.0 (neutral starting point)
    lora_dropout = 0.0,    # 0.0 is recommended for most tasks
    bias = "none",         # "none" is standard - don't add bias terms
    use_gradient_checkpointing = "unsloth",  # Unsloth's optimized GC
    random_state = 42,
    use_rslora = False,    # Rank-stabilized LoRA: try True for r > 32
    loftq_config = None,   # LoftQ quantization: advanced, leave None
)

# Check trainable parameters
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total     = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} = {100*trainable/total:.2f}%")
# → Trainable: 41,943,040 / 8,072,204,288 = 0.52%

# ── Step 3: Verify the chat template ──────────────────────────────────────
# The chat template formats your ShareGPT examples into the raw token format
# the model was trained on. Always use the correct template for your base model.
print("Chat template:", tokenizer.chat_template[:200])

# Test the template with a sample
sample = tokenizer.apply_chat_template([
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hi! How can I help?"},
], tokenize=False)
print("Formatted sample:\n", sample[:300])

# VRAM usage after loading:
if torch.cuda.is_available():
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"VRAM used: {vram_gb:.1f} GB")
    # → VRAM used: ~8.5 GB for Llama 3.1 8B with QLoRA

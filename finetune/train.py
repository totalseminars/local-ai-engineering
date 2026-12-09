# finetune/train.py
# Episode 10.05 — Training Configuration
from finetune.setup_model import model, tokenizer, MAX_SEQ_LENGTH
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import Dataset
import json

# Load your prepared dataset
with open("data/train.jsonl") as f:
    train_data = [json.loads(l) for l in f]
with open("data/eval.jsonl") as f:
    eval_data = [json.loads(l) for l in f]
train_dataset = Dataset.from_list(train_data)
eval_dataset  = Dataset.from_list(eval_data)

# ── Training arguments ────────────────────────────────────────────────────
training_args = TrainingArguments(
    # ── Output ────────────────────────────────────────────────────────
    output_dir = "./outputs/my-model-v1",

    # ── Batch size ────────────────────────────────────────────────────
    per_device_train_batch_size = 2,      # Start here. Increase if VRAM allows.
    per_device_eval_batch_size  = 2,
    gradient_accumulation_steps = 4,      # Effective batch = 2 * 4 = 8
    # Rule: if VRAM allows batch_size=4, halve gradient_accumulation to 2.
    # Keep effective batch size (batch * accum) constant = 8-16 for most tasks.

    # ── Learning rate ─────────────────────────────────────────────────
    learning_rate = 2e-4,                 # Good default for LoRA
    # Too high (>5e-4): loss may spike and not recover
    # Too low (<1e-5): very slow convergence, may need more steps
    lr_scheduler_type = "cosine",         # Cosine decay: best for LoRA
    warmup_steps = 50,                    # Warmup before peak LR: prevents early instability
    # Rule: warmup_steps ≈ 5% of total steps, minimum 20

    # ── Training duration ─────────────────────────────────────────────
    num_train_epochs = 3,                 # Start with 3. Monitor eval loss.
    # Alternative: max_steps = 500        # Use this for very large datasets
    # When to stop: when eval loss stops improving (early stopping)

    # ── Precision ─────────────────────────────────────────────────────
    fp16 = not torch.cuda.is_bf16_supported(),  # Use BF16 if Ampere+ GPU
    bf16 = torch.cuda.is_bf16_supported(),      # BF16 on RTX 3080+, A100, H100

    # ── Evaluation ────────────────────────────────────────────────────
    eval_strategy = "steps",
    eval_steps = 50,                      # Evaluate every 50 steps
    save_steps = 50,                      # Save checkpoint every 50 steps
    save_total_limit = 3,                 # Keep only last 3 checkpoints
    load_best_model_at_end = True,        # Auto-select best checkpoint at end
    metric_for_best_model = "eval_loss",

    # ── Optimization ──────────────────────────────────────────────────
    optim = "adamw_8bit",                 # 8-bit AdamW: saves ~8GB VRAM
    weight_decay = 0.01,                  # Mild regularization
    max_grad_norm = 1.0,                  # Gradient clipping: prevents exploding gradients

    # ── Logging ───────────────────────────────────────────────────────
    logging_steps = 10,
    report_to = "mlflow",                 # Or "wandb", "tensorboard", "none"

    # ── Miscellaneous ─────────────────────────────────────────────────
    seed = 42,
    dataloader_num_workers = 2,
    group_by_length = True,               # Batch similar-length examples: faster training
)

print(f"Effective batch size: "
      f"{training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print("Total steps: approx "
      f"{len(train_data) * training_args.num_train_epochs // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)}")

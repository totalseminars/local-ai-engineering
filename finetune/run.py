# finetune/run.py
# Episode 10.06 — Running the Fine-tuning Job
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import DataCollatorForSeq2Seq
from datasets import Dataset
import json, mlflow

# model / tokenizer / MAX_SEQ_LENGTH / training_args come from the previous
# episode's script (10.04 + 10.05); the course runs these as one notebook flow.
from finetune.train import model, tokenizer, MAX_SEQ_LENGTH, training_args

# ── Configure MLflow experiment tracking ─────────────────────────────────
mlflow.set_tracking_uri("./mlruns")    # Local MLflow server (set before the experiment)
mlflow.set_experiment("llama3-8b-finetuning")

# ── Load data ─────────────────────────────────────────────────────────────
with open("data/train.jsonl") as f:
    train_data = [json.loads(l) for l in f]
with open("data/eval.jsonl") as f:
    eval_data = [json.loads(l) for l in f]

# ── Format: apply chat template to convert ShareGPT → raw tokens ──────────
tokenizer = get_chat_template(tokenizer, chat_template="llama-3")


def format_examples(examples):
    # Batched input: examples["conversations"] is a list of conversations,
    # each a list of {"from": ..., "value": ...} turns
    texts = [
        tokenizer.apply_chat_template(
            convs,
            tokenize=False,
            add_generation_prompt=False,
        )
        for convs in examples["conversations"]
    ]
    return {"text": texts}


# Convert to HuggingFace Dataset and add the "text" column the trainer reads
train_dataset = Dataset.from_list([
    {"conversations": ex["conversations"]} for ex in train_data
]).map(format_examples, batched=True)
eval_dataset = Dataset.from_list([
    {"conversations": ex["conversations"]} for ex in eval_data
]).map(format_examples, batched=True)

# ── Build the SFT trainer ─────────────────────────────────────────────────
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = train_dataset,
    eval_dataset = eval_dataset,
    dataset_text_field = "text",
    max_seq_length = MAX_SEQ_LENGTH,
    dataset_num_proc = 2,
    packing = False,              # True packs short sequences: faster but worse for QA
    args = training_args,
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

# ── Log hyperparameters to MLflow ──────────────────────────────────────────
with mlflow.start_run(run_name="llama3-8b-r16-lr2e4"):
    mlflow.log_params({
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "lora_r": 16,
        "lora_alpha": 16,
        "learning_rate": training_args.learning_rate,
        "batch_size": training_args.per_device_train_batch_size,
        "gradient_accumulation": training_args.gradient_accumulation_steps,
        "num_epochs": training_args.num_train_epochs,
        "max_seq_length": MAX_SEQ_LENGTH,
        "train_examples": len(train_data),
        "eval_examples": len(eval_data),
    })

    # ── Run training ───────────────────────────────────────────────────
    print("Starting fine-tuning...")
    train_result = trainer.train()

    # ── Log final metrics ─────────────────────────────────────────────
    mlflow.log_metrics({
        "final_train_loss": train_result.training_loss,
        "train_steps": train_result.global_step,
        "train_runtime_hours": train_result.metrics["train_runtime"] / 3600,
    })
    print(f"Training complete in {train_result.metrics['train_runtime']/3600:.1f}h")
    print(f"Final train loss: {train_result.training_loss:.4f}")

# ── MONITORING during training: what to look for ─────────────────────────
# Healthy training:
# Step 10:  loss ~2.0-3.0  (high is expected at start)
# Step 50:  loss ~1.5-2.0  (should be decreasing)
# Step 100: loss ~1.0-1.5  (good progress)
# Step 200: loss ~0.8-1.2  (converging)
# Final:    train loss 0.5-1.0, eval loss similar to train loss
# Warning signs:
# Loss stays flat or increases → learning rate too high or dataset issue
# Train loss drops but eval loss rises → overfitting (reduce epochs or r)
# Loss drops to near 0 quickly → likely overfitting on small dataset
# Loss jumps erratically → learning rate too high or bad data examples

# ── COMMON FAILURE MODES AND FIXES ────────────────────────────────────────
# CUDA OOM: Reduce batch_size to 1, increase gradient_accumulation
#           Reduce max_seq_length. Switch to QLoRA if using LoRA.
# Loss NaN: learning_rate too high. Try 1e-4 or lower.
#           Check dataset for malformed examples (empty outputs).
# Model outputs gibberish: Chat template mismatch.
#           Ensure you're using the correct template for your base model.
# Model ignores instructions: Too few training examples or inconsistent format.
#           Check dataset quality. Increase examples or reduce r.

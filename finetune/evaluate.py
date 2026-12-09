# finetune/evaluate.py
# Episode 10.07 — Evaluating the Fine-tuned Model
from unsloth import FastLanguageModel
import json, torch
import matplotlib.pyplot as plt
import mlflow
from pathlib import Path

# model / tokenizer / trainer come from the training job (10.06); the course
# runs these as one notebook flow.
from finetune.run import model, tokenizer, trainer

# ── Load the fine-tuned model for inference ───────────────────────────────
FastLanguageModel.for_inference(model)   # Unsloth: 2x faster inference mode

# ── Level 1: Training curve analysis ──────────────────────────────────────
# Retrieve logged metrics from trainer
log_history = trainer.state.log_history
train_losses = [(l["step"], l["loss"])     for l in log_history if "loss" in l]
eval_losses  = [(l["step"], l["eval_loss"]) for l in log_history if "eval_loss" in l]

# Plot (save for MLflow logging)
fig, ax = plt.subplots(figsize=(10, 5))
if train_losses:
    steps, losses = zip(*train_losses)
    ax.plot(steps, losses, label="Train Loss", color="blue", alpha=0.7)
if eval_losses:
    steps, losses = zip(*eval_losses)
    ax.plot(steps, losses, label="Eval Loss", color="red", linewidth=2)
ax.set_xlabel("Training Steps")
ax.set_ylabel("Loss")
ax.set_title("Training Curves: watch for divergence between train and eval")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
Path("outputs").mkdir(exist_ok=True)
plt.savefig("outputs/training_curves.png", dpi=150)
mlflow.log_artifact("outputs/training_curves.png")

# Diagnose from curves:
final_train = train_losses[-1][1] if train_losses else None
final_eval  = eval_losses[-1][1]  if eval_losses  else None
if final_train and final_eval:
    gap = final_eval - final_train
    if gap > 0.3:
        print(f"WARNING: Large train/eval gap ({gap:.3f}): possible overfitting")
    elif final_eval > 2.0:
        print(f"WARNING: High eval loss ({final_eval:.3f}): model may be undertrained")
    else:
        print(f"Training looks healthy. Train: {final_train:.3f}, Eval: {final_eval:.3f}")


# ── Level 2: Automated test set evaluation ────────────────────────────────
def generate_response(prompt: str, max_new_tokens: int = 256) -> str:
    """Generate a response using the fine-tuned model."""
    messages = [{"role": "user", "content": prompt}]
    input_ids = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def evaluate_test_set(test_examples: list[dict], n_samples: int = 50) -> tuple[dict, list[dict]]:
    """Evaluate on a random sample of test examples."""
    import random
    sample = random.sample(test_examples, min(n_samples, len(test_examples)))
    results = []
    for ex in sample:
        convs = ex["conversations"]
        # Build the input (all turns except the last assistant turn)
        input_convs = [c for c in convs if c["from"] != "gpt"]
        expected    = [c["value"] for c in convs if c["from"] == "gpt"][-1]   # last assistant turn
        prompt = input_convs[-1]["value"]
        predicted = generate_response(prompt)
        # Simple metrics
        exact_match = predicted.strip() == expected.strip()
        contains_key = expected[:50].lower() in predicted.lower()  # First 50 chars of expected
        results.append({
            "prompt": prompt[:100],
            "expected": expected[:200],
            "predicted": predicted[:200],
            "exact_match": exact_match,
            "contains_key": contains_key,
        })
    metrics = {
        "exact_match_rate": sum(r["exact_match"] for r in results) / len(results),
        "key_content_rate": sum(r["contains_key"] for r in results) / len(results),
        "n_evaluated": len(results),
    }
    print(f"Exact match: {metrics['exact_match_rate']:.1%}")
    print(f"Key content: {metrics['key_content_rate']:.1%}")
    mlflow.log_metrics(metrics)
    return metrics, results


# ── Level 3: Qualitative evaluation checklist ─────────────────────────────
QUALITATIVE_CHECKLIST = """
Test these categories manually with 5-10 examples each:
1. TYPICAL CASES: standard examples similar to training data
→ Should be clearly better than base model
2. EDGE CASES: empty input, ambiguous input, very long input
→ Should handle gracefully, not hallucinate or crash
3. OUT-OF-SCOPE REQUESTS: asks for something outside the fine-tuning domain
→ Should degrade gracefully, not produce confident garbage
4. FORMAT COMPLIANCE: does it follow the required output format consistently?
→ The #1 reason to fine-tune: verify it works
5. GENERAL CAPABILITY REGRESSION: ask general knowledge questions
→ Fine-tuning should not degrade base model capabilities significantly
→ Test: "Explain what a REST API is": should still answer correctly
6. COMPARE TO BASE MODEL SIDE BY SIDE on the same prompts
→ Fine-tuned should be clearly better on your target task
"""


if __name__ == "__main__":
    with open("data/eval.jsonl") as f:
        test_examples = [json.loads(l) for l in f]
    # Run on 50 test examples, measure key content rate
    metrics, results = evaluate_test_set(test_examples, n_samples=50)
    print(QUALITATIVE_CHECKLIST)

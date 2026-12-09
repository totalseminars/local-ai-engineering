# finetune/dataset_prep.py
# Episode 10.03 — Dataset Preparation

# ── Dataset formats ────────────────────────────────────────────────────────
# FORMAT 1: ShareGPT (preferred for multi-turn, matches most chat templates)
sharegpt_example = {
    "conversations": [
        {"from": "system", "value": "You are a helpful coding assistant."},
        {"from": "human",  "value": "Write a Python function to reverse a string."},
        {"from": "gpt",    "value": "def reverse_string(s: str) -> str:\n    return s[::-1]"},
    ]
}

# FORMAT 2: Alpaca (simpler, good for single-turn instruction following)
alpaca_example = {
    "instruction": "Write a Python function to reverse a string.",
    "input": "",           # Optional additional context
    "output": "def reverse_string(s: str) -> str:\n    return s[::-1]",
}

# FORMAT 3: Raw text (for completion/continuation tasks, less common)
# {"text": "<|begin_of_text|>...<|end_of_text|>"}

# ── Building a quality dataset ─────────────────────────────────────────────
import json, random
from pathlib import Path
from dataclasses import dataclass
from typing import Iterator


@dataclass
class DatasetStats:
    total: int
    avg_input_tokens: float
    avg_output_tokens: float
    min_output_tokens: int
    max_output_tokens: int


def estimate_tokens(text: str) -> int:
    """Rough token estimate: 1 token ≈ 4 characters for English."""
    return len(text) // 4


def validate_example(example: dict, format: str = "sharegpt") -> tuple[bool, str]:
    """Validate a single dataset example. Returns (is_valid, reason_if_invalid)."""
    if format == "sharegpt":
        convs = example.get("conversations", [])
        if not convs:
            return False, "Empty conversations"
        # Guard malformed turns before touching c["from"] / c["value"]
        if not all(isinstance(c, dict) and isinstance(c.get("from"), str)
                   and isinstance(c.get("value"), str) for c in convs):
            return False, "Malformed turn (needs 'from' and 'value' strings)"
        if not any(c["from"] in ("human", "user") for c in convs):
            return False, "No human/user turn"
        if not any(c["from"] in ("gpt", "assistant") for c in convs):
            return False, "No assistant/gpt turn"
        last = convs[-1]
        if last["from"] not in ("gpt", "assistant"):
            return False, "Last turn must be assistant"
        output_tokens = estimate_tokens(last["value"])
        if output_tokens < 5:
            return False, f"Output too short: {output_tokens} tokens"
        if output_tokens > 2000:
            return False, f"Output too long: {output_tokens} tokens (may cause OOM)"
        return True, ""
    elif format == "alpaca":
        if not example.get("instruction"):
            return False, "Missing instruction"
        if not example.get("output"):
            return False, "Missing output"
        if estimate_tokens(example["output"]) < 5:
            return False, "Output too short"
        return True, ""
    return False, f"Unknown format: {format}"


def prepare_dataset(
    raw_examples: list[dict],
    format: str = "sharegpt",
    train_split: float = 0.9,
    shuffle: bool = True,
    seed: int = 42,
) -> tuple[list[dict], list[dict], DatasetStats]:
    """
    Validate, clean, split, and return (train_set, eval_set, stats).
    Always hold out at least 50 examples for evaluation.
    """
    random.seed(seed)
    # Validate and filter
    valid, rejected = [], []
    for ex in raw_examples:
        ok, reason = validate_example(ex, format)
        if ok:
            valid.append(ex)
        else:
            rejected.append((ex, reason))
    if rejected:
        print(f"Rejected {len(rejected)}/{len(raw_examples)} examples:")
        from collections import Counter
        reasons = Counter(r for _, r in rejected)
        for reason, count in reasons.most_common(5):
            print(f"  {count}x: {reason}")
    if len(valid) < 100:
        print(f"WARNING: Only {len(valid)} valid examples. Consider collecting more data.")
    if shuffle:
        random.shuffle(valid)
    if not valid:
        raise ValueError("No valid examples to split")
    # Split: hold out (1 - train_split) of the data, at least 50 examples when the
    # dataset is big enough (never more than half of it), capped at 200 for speed
    n_eval = len(valid) - int(len(valid) * train_split)
    n_eval = max(n_eval, min(50, len(valid) // 2))
    n_eval = min(n_eval, 200)
    if n_eval == 0 and len(valid) >= 2:
        n_eval = 1                        # Tiny corpora still get one eval example
    n_train = len(valid) - n_eval
    train = valid[:n_train]
    eval_ = valid[n_train:]
    # Compute stats
    if format == "sharegpt":
        outputs = [ex["conversations"][-1]["value"] for ex in valid]
        inputs  = [ex["conversations"][-2]["value"] if len(ex["conversations"]) >= 2
                   else "" for ex in valid]
    else:
        outputs = [ex["output"] for ex in valid]
        inputs  = [ex["instruction"] for ex in valid]
    stats = DatasetStats(
        total=len(valid),
        avg_input_tokens=sum(estimate_tokens(t) for t in inputs) / len(inputs),
        avg_output_tokens=sum(estimate_tokens(t) for t in outputs) / len(outputs),
        min_output_tokens=min(estimate_tokens(t) for t in outputs),
        max_output_tokens=max(estimate_tokens(t) for t in outputs),
    )
    print(f"Dataset ready: {len(train)} train, {len(eval_)} eval")
    print(f"Avg output: {stats.avg_output_tokens:.0f} tokens "
          f"(min: {stats.min_output_tokens}, max: {stats.max_output_tokens})")
    return train, eval_, stats


# ── Save in the format Unsloth/HuggingFace Datasets expects ───────────────
def save_dataset(examples: list[dict], path: str) -> None:
    """Save as JSONL: one example per line."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Saved {len(examples)} examples to {path}")


# ── Data quality guidelines ────────────────────────────────────────────────
QUALITY_GUIDELINES = """
WHAT MAKES A GOOD FINE-TUNING EXAMPLE:
✓ Clear, unambiguous instruction
✓ Output is exactly what you want: not "good enough", exactly right
✓ Consistent format across all examples (if you want JSON, always use JSON)
✓ Covers the full range of inputs the model will see in production
✓ Includes edge cases (empty input, ambiguous input, out-of-scope request)
✓ Output length is appropriate: not padded, not truncated
WHAT RUINS A DATASET:
✗ Inconsistent output format across examples
✗ Outputs that are copy-pasted with minor edits: model learns the pattern, not the task
✗ All examples are easy/typical: no variety
✗ Outputs that contain errors or hallucinations
✗ Imbalanced classes (100% of examples are one type)
✗ Leakage between train and eval sets
MINIMUM VIABLE DATASET SIZES:
Style/format transfer: 200-500 examples
Domain adaptation: 500-2,000 examples
New task learning: 1,000-5,000 examples
These are minimums. More is almost always better up to ~50K examples.
"""


if __name__ == "__main__":
    import sys

    # Usage: python finetune/dataset_prep.py raw_examples.jsonl [sharegpt|alpaca]
    src = sys.argv[1] if len(sys.argv) > 1 else None
    fmt = sys.argv[2] if len(sys.argv) > 2 else "sharegpt"
    if src:
        with open(src) as f:
            raw_examples = [json.loads(line) for line in f if line.strip()]
    else:
        raw_examples = [sharegpt_example] * 120   # demo only
    train, eval_, stats = prepare_dataset(raw_examples, format=fmt)
    save_dataset(train, "data/train.jsonl")
    save_dataset(eval_, "data/eval.jsonl")
    print(QUALITY_GUIDELINES)

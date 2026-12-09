"""Chapter 10 — MLOps & Fine-tuning.

    dataset_prep.py   10.03 Dataset Preparation
    train.py          10.04 Unsloth setup (model + LoRA adapter) + 10.05 TrainingArguments
    run.py            10.06 Running the fine-tuning job (SFTTrainer + MLflow)
    evaluate.py       10.07 Evaluating the fine-tuned model
    merge_export.py   10.08 Merging, GGUF export, Ollama deploy & MLOps patterns

The course presents these as one sequential notebook-style flow: each script
picks up the names (model, tokenizer, trainer, ...) defined by the previous one.
"""

# finetune/merge_export.py
# Episode 10.08 — Merging, Export & MLOps Patterns
from unsloth import FastLanguageModel
import subprocess, mlflow, json
from pathlib import Path

# model / tokenizer / MAX_SEQ_LENGTH come from the training flow (10.04-10.06);
# the course runs these as one notebook flow.
from finetune.run import model, tokenizer, MAX_SEQ_LENGTH

# ── Step 1: Save the LoRA adapter (fast, keeps adapter separate) ──────────
# Good for: version control, sharing the delta, serving with PEFT
model.save_pretrained("outputs/my-model-v1-adapter")
tokenizer.save_pretrained("outputs/my-model-v1-adapter")
print("Adapter saved (small: just the LoRA weights)")

# ── Step 2: Merge adapter into base model ─────────────────────────────────
# Required for: standalone deployment, GGUF export, full model serving
merged_model, merged_tokenizer = FastLanguageModel.from_pretrained(
    model_name="outputs/my-model-v1-adapter",
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=False,   # Load at full precision for merge
)
merged_model.save_pretrained_merged(
    "outputs/my-model-v1-merged",
    merged_tokenizer,
    save_method="merged_16bit",   # Full BF16 merge
)
print("Merged model saved (same size as base model, fully standalone)")

# ── Step 3: Export to GGUF for Ollama/llama.cpp ───────────────────────────
# Unsloth can export directly to GGUF with quantization
# Export at Q4_K_M (recommended for most deployments)
merged_model.save_pretrained_gguf(
    "outputs/my-model-v1-gguf",
    merged_tokenizer,
    quantization_method="q4_k_m",   # Q4_K_M: best quality/size balance
    # Options: "f16", "q8_0", "q4_k_m", "q4_k_s", "q3_k_m"
)
# → Outputs: outputs/my-model-v1-gguf/unsloth.Q4_K_M.gguf

# Also save Q8 for higher quality inference if VRAM allows
merged_model.save_pretrained_gguf(
    "outputs/my-model-v1-gguf",
    merged_tokenizer,
    quantization_method="q8_0",
)

# ── Step 4: Deploy to Ollama ──────────────────────────────────────────────
MODELFILE = """FROM ./outputs/my-model-v1-gguf/unsloth.Q4_K_M.gguf
SYSTEM "You are a helpful assistant specialized in [your domain]."
PARAMETER temperature 0.3
PARAMETER top_p 0.9
PARAMETER num_predict 1024
"""
Path("Modelfile").write_text(MODELFILE)
subprocess.run(["ollama", "create", "my-model-v1", "-f", "Modelfile"], check=True)
subprocess.run(["ollama", "run",   "my-model-v1", "Hello, can you help me?"], check=True)
print("Model deployed to Ollama as 'my-model-v1'")

# ── MLflow: full experiment tracking setup ────────────────────────────────
mlflow.set_tracking_uri("./mlruns")
mlflow.set_experiment("llm-finetuning")
# View experiments: mlflow ui --backend-store-uri ./mlruns
# Runs at: http://localhost:5000

# Log the GGUF artifact for traceability
with mlflow.start_run(run_name="export"):
    mlflow.log_artifact("outputs/my-model-v1-gguf/unsloth.Q4_K_M.gguf")
    mlflow.log_artifact("outputs/my-model-v1-adapter/adapter_config.json")
    mlflow.set_tags({
        "base_model": "meta-llama/Llama-3.1-8B-Instruct",
        "status": "production",
        "deployment": "ollama:my-model-v1",
    })

# ── MLOps patterns: reproducibility ──────────────────────────────────────
# 1. DATASET VERSIONING: always hash your dataset
import hashlib


def dataset_hash(path: str) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()[:8]


# Log with every run:
# mlflow.log_param("dataset_hash", dataset_hash("data/train.jsonl"))

# 2. CONFIG AS CODE: store training config as a file, not just params
TRAINING_CONFIG = {
    "base_model": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "lora_r": 16, "lora_alpha": 16,
    "learning_rate": 2e-4,
    "num_epochs": 3,
    "batch_size": 2, "gradient_accumulation": 4,
    "max_seq_length": 2048,
}
Path("configs").mkdir(exist_ok=True)
Path("configs/training_v1.json").write_text(json.dumps(TRAINING_CONFIG, indent=2))
# mlflow.log_artifact("configs/training_v1.json")

# 3. MODEL REGISTRY: promote good runs to staging/production
# client = mlflow.tracking.MlflowClient()
# client.create_registered_model("my-domain-llm")
# client.create_model_version("my-domain-llm", "runs:/<run_id>/model", "1")
# client.transition_model_version_stage("my-domain-llm", "1", "Production")

# 4. ROLLBACK: if production model degrades, revert to previous:
# ollama rm my-model-v1
# ollama create my-model-v1 -f Modelfile.v0  (from previous Modelfile)

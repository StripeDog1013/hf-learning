from pathlib import Path

# ============================================================
# Project
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_ROOT / "src"
MODEL_DIR = PROJECT_ROOT / "models"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = PROJECT_ROOT / "logs"

# ============================================================
# Device
# ============================================================

USE_CUDA_VISIBLE_DEVICES = True

PHYSICAL_CUDA_ID = 0
CUDA_ID = 0

# ============================================================
# Random Seed
# ============================================================

SEED = 42

# ============================================================
# Model
# ============================================================

LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BEST_MODEL_DIR = MODEL_DIR / "best"
LATEST_MODEL_DIR = MODEL_DIR / "latest"

# ============================================================
# ONNX
# ============================================================

ONNX_MODEL_PATH = MODEL_DIR / "model.onnx"
ONNX_MODEL_NAME = "distilbert-base-uncased"
ONNX_OPSET = 17

# ============================================================
# Benchmark
# ============================================================

NUM_BENCHMARK_RUNS = 20

# ============================================================
# API
# ============================================================

API_MODEL_NAME = LLM_MODEL_NAME
API_HOST = "127.0.0.1"
API_PORT = 8000

# ============================================================
# Hugging Face Hub
# ============================================================

HF_REPO_ID = "StripeShibaDog/mlops-demo"

# ============================================================
# Logging
# ============================================================

SAVE_LOG = True

# ============================================================
# Utility
# ============================================================

def create_dirs():

    for directory in [
        MODEL_DIR,
        CHECKPOINT_DIR,
        OUTPUT_DIR,
        LOG_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
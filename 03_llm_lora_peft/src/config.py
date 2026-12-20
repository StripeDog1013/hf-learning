"""
03_llm_lora_peft

LoRA学習設定
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# ==================================================
# Model
# ==================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

TRUST_REMOTE_CODE = True

# ==================================================
# Device
# ==================================================

CUDA_ID = 0

USE_FP16 = False

# ==================================================
# Dataset
# ==================================================

TRAIN_FILE = str(ROOT_DIR / "data" / "train.jsonl")
VALID_FILE = str(ROOT_DIR / "data" / "valid.jsonl")

MAX_LENGTH = 256

# ==================================================
# Training
# ==================================================

NUM_EPOCHS = 3

BATCH_SIZE = 4

LEARNING_RATE = 2e-4

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.03

# ==================================================
# LoRA
# ==================================================

LORA_R = 16

LORA_ALPHA = 32

LORA_DROPOUT = 0.05

# ==================================================
# Logging
# ==================================================

LOGGING_STEPS = 10

SAVE_STEPS = 50

EVAL_STEPS = 50

# ==================================================
# Output
# ==================================================

OUTPUT_DIR = str(ROOT_DIR / "checkpoints")

LOG_DIR = str(ROOT_DIR / "logs")

# ==================================================
# Checkpoint
# ==================================================

SAVE_TOTAL_LIMIT = 3

LOAD_BEST_MODEL_AT_END = True

# ==================================================
# Evaluation
# ==================================================

EVALUATION_STRATEGY = "steps"

SAVE_STRATEGY = "steps"

# ==================================================
# Reproducibility
# ==================================================

SEED = 42

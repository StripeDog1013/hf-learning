"""
04_vit_image_classification

ViT画像分類設定
"""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# ==================================================
# Model
# ==================================================

MODEL_NAME = "google/vit-base-patch16-224"

# ==================================================
# Dataset
# ==================================================

DATASET_NAME = "AI-Lab-Makerere/beans"

# ==================================================
# Device
# ==================================================

# 物理GPUを1枚だけ見せる
USE_CUDA_VISIBLE_DEVICES = True

# 0: RTX 4070 Ti
# 1: RTX 4000 Ada
PHYSICAL_CUDA_ID = 0

# CUDA_VISIBLE_DEVICES適用後、Pythonからは選んだGPUが cuda:0 に見える
CUDA_ID = 0

if USE_CUDA_VISIBLE_DEVICES:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(PHYSICAL_CUDA_ID))

# ==================================================
# Image
# ==================================================

IMAGE_SIZE = 224

# ==================================================
# Training
# ==================================================

LOCAL_IMAGE_DATA_DIR = ROOT_DIR / "data" / "images"

USE_LOCAL_IMAGE_FOLDER = True

NUM_EPOCHS = 5

BATCH_SIZE = 16

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

WARMUP_RATIO = 0.03

# ==================================================
# Logging
# ==================================================

LOGGING_STEPS = 10

SAVE_STEPS = 100

EVAL_STEPS = 100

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

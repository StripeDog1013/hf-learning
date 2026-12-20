"""
05_segformer_segmentation

SegFormer Semantic Segmentation
"""

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# ==================================================
# Model
# ==================================================

MODEL_NAME = (
    "nvidia/segformer-b0-finetuned-ade-512-512"
)

# ==================================================
# Dataset
# ==================================================

DATASET_NAME = (
    "merve/scene_parse_150"
)

# ==================================================
# Device
# ==================================================

USE_CUDA_VISIBLE_DEVICES = True

PHYSICAL_CUDA_ID = 0

CUDA_ID = 0

if USE_CUDA_VISIBLE_DEVICES:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(PHYSICAL_CUDA_ID))

# ==================================================
# Image
# ==================================================

IMAGE_SIZE = 512

# ==================================================
# Training
# ==================================================

LOCAL_DATA_DIR = ROOT_DIR / "data" / "scene_parse_150"

USE_LOCAL_IMAGE_FOLDER = False

NUM_EPOCHS = 3

BATCH_SIZE = 8

EVAL_BATCH_SIZE = 4

LEARNING_RATE = 6e-5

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

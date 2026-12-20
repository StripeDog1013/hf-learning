import os
from pathlib import Path


# ============================================================
# Project Paths
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
IMAGE_DIR = DATA_DIR / "images"
CAPTION_DIR = DATA_DIR / "captions"
DATASET_DIR = DATA_DIR / "dataset"

MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"

SDXL_LORA_DIR = CHECKPOINT_DIR / "sdxl_lora"
FLUX_LORA_DIR = CHECKPOINT_DIR / "flux_lora"


# ============================================================
# GPU Settings
# ============================================================

# RTX4070Ti   : 0
# RTX4000 Ada : 1
PHYSICAL_CUDA_ID = 0

USE_CUDA_VISIBLE_DEVICES = True

# CUDA_VISIBLE_DEVICES使用時は基本的に cuda:0
CUDA_ID = 0

if USE_CUDA_VISIBLE_DEVICES:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(PHYSICAL_CUDA_ID))


# ============================================================
# Model Settings
# ============================================================

SDXL_BASE_MODEL_NAME = (
    "stabilityai/stable-diffusion-xl-base-1.0"
)

FLUX_BASE_MODEL_NAME = (
    "black-forest-labs/FLUX.1-dev"
)


# ============================================================
# Generation Settings
# ============================================================

PROMPT = (
    "a daifuku_cat wearing a wizard hat, blue eyes, cream white fur, gray tabby markings on face, striped tail, realistic, highly detailed, soft lighting,"
)

NEGATIVE_PROMPT = (
    "low quality, blurry, bad anatomy"
)

TRAIN_HEIGHT = 768
TRAIN_WIDTH = 768
GEN_HEIGHT = 1024
GEN_WIDTH = 1024

NUM_INFERENCE_STEPS = 30
GUIDANCE_SCALE = 7.5

SEED = 42


# ============================================================
# LoRA Settings
# ============================================================

LORA_RANK = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0

LEARNING_RATE = 1e-4
TRAIN_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8
NUM_EPOCHS = 3

MAX_GRAD_NORM = 1.0

SAVE_STEPS = 100

LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"
LORA_SCALE = 0.8
FLUX_LORA_SCALE = 1.0
MERGE_LORA_SCALE = 1.0

MERGED_MODEL_DIR = MODEL_DIR / "merged_sdxl_lora"

# ============================================================
# Dataset Settings
# ============================================================

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
)

DEFAULT_CAPTION = (
    "a high quality cat with blue eyes, cream white fur, gray tabby markings on face, and striped tail image"
)

VALID_RATIO = 0.1


# ============================================================
# Utility
# ============================================================

def create_dirs():

    directories = [
        DATA_DIR,
        IMAGE_DIR,
        CAPTION_DIR,
        DATASET_DIR,
        MODEL_DIR,
        OUTPUT_DIR,
        CHECKPOINT_DIR,
        SDXL_LORA_DIR,
        FLUX_LORA_DIR,
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

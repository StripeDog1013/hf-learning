import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


# ==================================================
# Model
# ==================================================

MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"

# 軽量確認用に使う場合
# MODEL_NAME = "stabilityai/sd-turbo"

GENERATION_DEFAULTS = {
    "stabilityai/sd-turbo": (4, 0.0),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": (50, 7.5),
}

# ==================================================
# Dataset
# ==================================================

DATA_DIR = ROOT_DIR / "data" / "daifuku"

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
]

INSTANCE_PROMPT = (
    "a photo of daifuku_cat" # "a photo of sks cat"
)

CLASS_PROMPT = (
    "a photo of a cat"
)


# ==================================================
# Image
# ==================================================

IMAGE_SIZE = 512


# ==================================================
# Training
# ==================================================

NUM_EPOCHS = 30

BATCH_SIZE = 1

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 0.01

GRADIENT_ACCUMULATION_STEPS = 4

MAX_GRAD_NORM = 1.0

SEED = 42


# ==================================================
# LoRA
# ==================================================

LORA_RANK = 4

LORA_ALPHA = 4

LORA_DROPOUT = 0.0


# ==================================================
# Device
# ==================================================

CUDA_ID = 0

USE_CUDA_VISIBLE_DEVICES = True

PHYSICAL_CUDA_ID = 0

if USE_CUDA_VISIBLE_DEVICES:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(PHYSICAL_CUDA_ID))


# ==================================================
# Output
# ==================================================

OUTPUT_DIR = ROOT_DIR / "checkpoints"

LORA_OUTPUT_DIR = OUTPUT_DIR / "lora"
LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"

LOG_DIR = ROOT_DIR / "logs"

SAMPLE_OUTPUT_DIR = ROOT_DIR / "outputs"


# ==================================================
# Inference
# ==================================================

INFERENCE_PROMPT = (
    # "a photo of sks cat wearing a wizard hat, "
    # "a photo of daifuku_cat wearing a wizard hat,"
    # "a photo of daifuku_cat, blue eyes, cream white fur, gray tabby markings on face, striped tail, highly detailed, realistic"
    "a photo of daifuku_cat wearing a wizard hat, blue eyes, cream white fur, gray tabby markings on face, striped tail, realistic, highly detailed, soft lighting,"
    # professional daifuku_cat photography of daifuku_cat, blue eyes, cream colored fur, gray facial stripes, striped tail, natural lighting, ultra realistic
    # cute portrait of daifuku_cat, bright blue eyes, cream white fur, gray striped face, fluffy tail, cinematic lighting
    "high quality, detailed"
)

NEGATIVE_PROMPT = (
    # "low quality, blurry, distorted"
    "cartoon, anime, painting, illustration, blurry, low quality, distorted, deformed, extra limbs, extra ears, duplicate, bad anatomy, cropped"
)

NUM_INFERENCE_STEPS, GUIDANCE_SCALE = GENERATION_DEFAULTS[MODEL_NAME]

INFERENCE_SEED = 1234

GENERATION_KWARGS = {
    "prompt": INFERENCE_PROMPT,
    "negative_prompt": NEGATIVE_PROMPT,
    "num_inference_steps": NUM_INFERENCE_STEPS,
    "guidance_scale": GUIDANCE_SCALE,
}

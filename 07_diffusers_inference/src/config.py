import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


# ==================================================
# Model
# ==================================================

# MODEL_NAME = "stabilityai/sd-turbo"
# 通常のStable Diffusion v1.5を使う場合はこちら
MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"

GENERATION_DEFAULTS = {
    "stabilityai/sd-turbo": (4, 0.0),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": (50, 7.5),
}

# ==================================================
# Device
# ==================================================

CUDA_ID = 0

USE_CUDA_VISIBLE_DEVICES = True

PHYSICAL_CUDA_ID = 0

if USE_CUDA_VISIBLE_DEVICES:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(PHYSICAL_CUDA_ID))


# ==================================================
# Generation
# ==================================================

PROMPT = (
    "a cute shiba inu wearing a space suit, "
    "cinematic lighting, highly detailed"
)

NEGATIVE_PROMPT = (
    "low quality, blurry, distorted"
)

NUM_INFERENCE_STEPS, GUIDANCE_SCALE = GENERATION_DEFAULTS[MODEL_NAME]

WIDTH = 512

HEIGHT = 512

SEED = 42


# ==================================================
# Output
# ==================================================

OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_FILE = "generated.png"

GENERATION_KWARGS = {
    "prompt": PROMPT,
    "negative_prompt": NEGATIVE_PROMPT,
    "num_inference_steps": NUM_INFERENCE_STEPS,
    "guidance_scale": GUIDANCE_SCALE,
    "width": WIDTH,
    "height": HEIGHT,
}

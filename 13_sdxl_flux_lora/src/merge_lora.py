import os

from config import (
    CUDA_ID,
    MODEL_DIR,
    PHYSICAL_CUDA_ID,
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    USE_CUDA_VISIBLE_DEVICES,
    create_dirs,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        PHYSICAL_CUDA_ID
    )

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from diffusers import StableDiffusionXLPipeline

from device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
)
from utils import (
    print_header,
    save_json,
)


LORA_WEIGHT_NAME = "pytorch_lora_weights.safetensors"
LORA_SCALE = 1.0

MERGED_MODEL_DIR = MODEL_DIR / "merged_sdxl_lora"


def load_pipeline(
    device: torch.device,
):
    dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.float32
    )

    pipe = StableDiffusionXLPipeline.from_pretrained(
        SDXL_BASE_MODEL_NAME,
        torch_dtype=dtype,
        variant=(
            "fp16"
            if device.type == "cuda"
            else None
        ),
        use_safetensors=True,
    )

    pipe.to(device)

    pipe.load_lora_weights(
        SDXL_LORA_DIR,
        weight_name=LORA_WEIGHT_NAME,
    )

    pipe.fuse_lora(
        lora_scale=LORA_SCALE,
    )

    pipe.unload_lora_weights()

    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pipe.unet.to(device)
    pipe.vae.to(device)

    return pipe


def main():

    print_header("Merge SDXL LoRA")

    create_dirs()

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    lora_path = (
        SDXL_LORA_DIR
        / LORA_WEIGHT_NAME
    )

    if not lora_path.exists():
        raise FileNotFoundError(
            f"LoRA weight not found: {lora_path}\n"
            "Please run train_sdxl_lora.py first."
        )

    print_header("LoRA")
    print(lora_path)
    print(f"Scale: {LORA_SCALE}")

    pipe = load_pipeline(
        device=device
    )

    MERGED_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pipe.save_pretrained(
        MERGED_MODEL_DIR,
        safe_serialization=True,
    )

    save_json(
        {
            "script": "merge_lora.py",
            "base_model": SDXL_BASE_MODEL_NAME,
            "lora_dir": str(SDXL_LORA_DIR),
            "lora_weight": LORA_WEIGHT_NAME,
            "lora_scale": LORA_SCALE,
            "merged_model_dir": str(MERGED_MODEL_DIR),
        },
        MERGED_MODEL_DIR / "merge_log.json",
    )

    print_header("Saved")
    print(f"Merged model: {MERGED_MODEL_DIR}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()
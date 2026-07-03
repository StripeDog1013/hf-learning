import os

from config import (
    FLUX_BASE_MODEL_NAME,
    FLUX_LORA_DIR,
    GUIDANCE_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PHYSICAL_CUDA_ID,
    PROMPT,
    SEED,
    USE_CUDA_VISIBLE_DEVICES,
    LORA_WEIGHT_NAME,
    LORA_SCALE,
    create_dirs,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        PHYSICAL_CUDA_ID
    )

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from diffusers import FluxPipeline

from device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
)
from utils import (
    get_timestamp,
    print_header,
    save_generation_log,
    save_image,
    save_text,
    set_seed,
)

LORA_SCALE = 1.0

def load_pipeline(
    device: torch.device,
):
    dtype = (
        torch.bfloat16
        if device.type == "cuda"
        else torch.float32
    )

    pipe = FluxPipeline.from_pretrained(
        FLUX_BASE_MODEL_NAME,
        torch_dtype=dtype,
    )

    pipe.load_lora_weights(
        FLUX_LORA_DIR,
        weight_name=LORA_WEIGHT_NAME,
    )

    # FLUXは重いので、まずはCPU offloadで安定優先
    if device.type == "cuda":
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    else:
        pipe.to(device)

    return pipe


def generate_image(
    pipe,
):
    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    image = pipe(
        prompt=PROMPT,
        height=GEN_HEIGHT,
        width=GEN_WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    ).images[0]

    return image


def main():

    print_header("FLUX LoRA Inference")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=0
    )

    print_device_info(
        cuda_id=0
    )

    lora_path = (
        FLUX_LORA_DIR
        / LORA_WEIGHT_NAME
    )

    if not lora_path.exists():
        raise FileNotFoundError(
            f"FLUX LoRA weight not found: {lora_path}\n"
            "FLUX LoRA training is currently treated as optional/paused."
        )

    print_header("Prompt")
    print(PROMPT)

    print_header("LoRA")
    print(lora_path)
    print(f"Scale: {LORA_SCALE}")

    pipe = load_pipeline(
        device=device
    )

    # 対応Diffusersではfuse_loraでスケール反映
    try:
        pipe.fuse_lora(
            lora_scale=LORA_SCALE
        )
        print("LoRA fused.")
    except Exception as e:
        print(f"LoRA fuse skipped: {e}")

    image = generate_image(
        pipe=pipe
    )

    timestamp = get_timestamp()

    image_path = (
        OUTPUT_DIR
        / f"flux_lora_{timestamp}.png"
    )

    save_image(
        image,
        image_path,
    )

    save_text(
        PROMPT,
        image_path.with_suffix(".txt"),
    )

    log_path = save_generation_log(
        {
            "script": "inference_flux_lora.py",
            "base_model": FLUX_BASE_MODEL_NAME,
            "lora_dir": str(FLUX_LORA_DIR),
            "lora_weight": LORA_WEIGHT_NAME,
            "lora_scale": LORA_SCALE,
            "prompt": PROMPT,
            "height": GEN_HEIGHT,
            "width": GEN_WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "seed": SEED,
            "output": str(image_path),
        },
        OUTPUT_DIR,
    )

    print_header("Saved")
    print(f"Image: {image_path}")
    print(f"Log  : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()
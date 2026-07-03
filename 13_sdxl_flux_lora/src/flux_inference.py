import os

from config import (
    FLUX_BASE_MODEL_NAME,
    GUIDANCE_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PHYSICAL_CUDA_ID,
    PROMPT,
    SEED,
    USE_CUDA_VISIBLE_DEVICES,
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

    if device.type == "cuda":
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    else:
        pipe.to(device)

    return pipe


def generate_image(
    pipe,
    device: torch.device,
):
    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    # FLUX.1-dev は negative_prompt を基本的に使わない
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

    print_header("FLUX Base Inference")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=0
    )

    print_device_info(
        cuda_id=0
    )

    print_header("Prompt")
    print(PROMPT)

    pipe = load_pipeline(
        device=device
    )

    image = generate_image(
        pipe=pipe,
        device=device,
    )

    timestamp = get_timestamp()

    image_path = (
        OUTPUT_DIR
        / f"flux_base_{timestamp}.png"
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
            "script": "flux_inference.py",
            "model": FLUX_BASE_MODEL_NAME,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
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
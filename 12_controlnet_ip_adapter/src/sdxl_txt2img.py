from config import (
    BASE_MODEL_NAME,
    CUDA_ID,
    GUIDANCE_SCALE,
    HEIGHT,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SEED,
    WIDTH,
    create_dirs,
)

import torch
from diffusers import StableDiffusionXLPipeline

from hf_learning.device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
    set_seed,
)
from hf_learning.diffusion import load_sdxl_pipeline
from hf_learning.images import save_image
from hf_learning.utils import get_timestamp, print_header, save_log


def load_pipeline(device: torch.device):
    return load_sdxl_pipeline(StableDiffusionXLPipeline, BASE_MODEL_NAME, device)


def generate_image(
    pipe, device: torch.device, prompt: str = PROMPT, seed: int = SEED, **kwargs
):
    return pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=torch.Generator(device=device).manual_seed(seed),
        **kwargs,
    ).images[0]


def main():

    print_header("SDXL Text-to-Image")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    print_header("Prompt")
    print(PROMPT)

    print_header("Negative Prompt")
    print(NEGATIVE_PROMPT)

    pipe = load_pipeline(
        device=device
    )

    image = generate_image(
        pipe=pipe,
        device=device,
    )

    output_path = (
        OUTPUT_DIR
        / f"sdxl_txt2img_{get_timestamp()}.png"
    )

    save_image(image, output_path, prompt=PROMPT)

    log_path = save_log(
        {
            "script": "sdxl_txt2img.py",
            "base_model": BASE_MODEL_NAME,
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": HEIGHT,
            "width": WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "seed": SEED,
            "output": str(output_path),
        },
        OUTPUT_DIR,
        prefix="generation_log",
    )

    print_header("Saved")
    print(f"Image: {output_path}")
    print(f"Log  : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()

import os

from config import (
    CUDA_ID,
    GUIDANCE_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PHYSICAL_CUDA_ID,
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    SEED,
    USE_CUDA_VISIBLE_DEVICES,
    MERGED_MODEL_DIR,
    LORA_WEIGHT_NAME,
    LORA_SCALE,
    create_dirs,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_CUDA_ID)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from diffusers import StableDiffusionXLPipeline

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


# ============================================================
# Settings
# ============================================================

# "base" / "lora" / "merged"
MODE = "lora"

PROMPTS = [
    "a daifuku_cat sitting on a sofa, blue eyes, cream white fur, realistic",
    "a daifuku_cat wearing a wizard hat, fantasy style, highly detailed",
    "a daifuku_cat sleeping near a window, soft lighting, cozy room",
    "a daifuku_cat in a flower garden, cinematic, high quality",
    "a daifuku_cat as a cute mascot character, soft and fluffy",
]


def load_pipeline(
    device: torch.device,
):
    dtype = (
        torch.float16
        if device.type == "cuda"
        else torch.float32
    )

    if MODE == "merged":
        model_path = MERGED_MODEL_DIR
    else:
        model_path = SDXL_BASE_MODEL_NAME

    pipe = StableDiffusionXLPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        variant=(
            "fp16"
            if device.type == "cuda" and MODE != "merged"
            else None
        ),
        use_safetensors=True,
    )

    pipe.to(device)

    if MODE == "lora":
        pipe.load_lora_weights(
            SDXL_LORA_DIR,
            weight_name=LORA_WEIGHT_NAME,
        )

        pipe.fuse_lora(
            lora_scale=LORA_SCALE,
        )

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print_header("xFormers enabled.")
    except Exception as e:
        print_header(f"xFormers disabled: {e}")

    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pipe.unet.to(device)
    pipe.vae.to(device)

    return pipe


def generate_image(
    pipe,
    prompt: str,
    seed: int,
    device: torch.device,
):
    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    image = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        height=GEN_HEIGHT,
        width=GEN_WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    ).images[0]

    return image


def main():

    print_header("Batch SDXL Inference")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    if MODE not in ["base", "lora", "merged"]:
        raise ValueError(
            "MODE must be one of: base, lora, merged"
        )

    print_header("Mode")
    print(MODE)

    pipe = load_pipeline(
        device=device
    )

    batch_timestamp = get_timestamp()
    logs = []

    for i, prompt in enumerate(PROMPTS, start=1):

        seed = SEED + i

        print_header(
            f"Generate {i}/{len(PROMPTS)}"
        )

        print(prompt)

        image = generate_image(
            pipe=pipe,
            prompt=prompt,
            seed=seed,
            device=device,
        )

        output_path = (
            OUTPUT_DIR
            / f"batch_{MODE}_{batch_timestamp}_{i:03d}.png"
        )

        save_image(
            image,
            output_path,
        )

        save_text(
            prompt,
            output_path.with_suffix(".txt"),
        )

        logs.append(
            {
                "index": i,
                "mode": MODE,
                "prompt": prompt,
                "negative_prompt": NEGATIVE_PROMPT,
                "height": GEN_HEIGHT,
                "width": GEN_WIDTH,
                "num_inference_steps": NUM_INFERENCE_STEPS,
                "guidance_scale": GUIDANCE_SCALE,
                "seed": seed,
                "output": str(output_path),
            }
        )

        print(f"Saved: {output_path}")

    log_path = save_generation_log(
        {
            "script": "batch_inference.py",
            "mode": MODE,
            "base_model": SDXL_BASE_MODEL_NAME,
            "lora_dir": str(SDXL_LORA_DIR),
            "merged_model_dir": str(MERGED_MODEL_DIR),
            "items": logs,
        },
        OUTPUT_DIR,
    )

    print_header("Finished")
    print(f"Log: {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()
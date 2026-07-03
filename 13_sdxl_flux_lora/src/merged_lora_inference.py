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
    PROMPT,
    SEED,
    USE_CUDA_VISIBLE_DEVICES,
    MERGED_MODEL_DIR,
    create_dirs,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        PHYSICAL_CUDA_ID
    )

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pipeline_utils import load_merged_sdxl_pipeline
import torch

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

def generate_image(
    pipe,
    device: torch.device,
):
    generator = torch.Generator(
        device=device
    ).manual_seed(SEED)

    image = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        height=GEN_HEIGHT,
        width=GEN_WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    ).images[0]

    return image


def main():

    print_header("Merged SDXL LoRA Inference")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    if not MERGED_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Merged model not found: {MERGED_MODEL_DIR}\n"
            "Please run merge_lora.py first."
        )

    print_header("Merged Model")
    print(MERGED_MODEL_DIR)

    print_header("Prompt")
    print(PROMPT)

    pipe = load_merged_sdxl_pipeline(device)

    image = generate_image(
        pipe=pipe,
        device=device,
    )

    timestamp = get_timestamp()

    output_path = (
        OUTPUT_DIR
        / f"merged_sdxl_lora_{timestamp}.png"
    )

    save_image(
        image,
        output_path,
    )

    save_text(
        PROMPT,
        output_path.with_suffix(".txt"),
    )

    log_path = save_generation_log(
        {
            "script": "merged_lora_inference.py",
            "merged_model_dir": str(MERGED_MODEL_DIR),
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": GEN_HEIGHT,
            "width": GEN_WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "seed": SEED,
            "output": str(output_path),
        },
        OUTPUT_DIR,
    )

    print_header("Saved")
    print(f"Image: {output_path}")
    print(f"Log  : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()
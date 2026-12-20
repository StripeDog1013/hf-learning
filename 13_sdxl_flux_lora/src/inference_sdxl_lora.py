from config import (
    CUDA_ID,
    GUIDANCE_SCALE,
    GEN_WIDTH,
    GEN_HEIGHT,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    SEED,
    LORA_WEIGHT_NAME,
    LORA_SCALE,
    create_dirs,
)

from pipeline_utils import generate_sdxl_image, load_sdxl_lora_pipeline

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


def main():

    print_header("SDXL LoRA Inference")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    lora_path = SDXL_LORA_DIR / LORA_WEIGHT_NAME

    if not lora_path.exists():
        raise FileNotFoundError(
            f"LoRA weight not found: {lora_path}\n"
            "Please run train_sdxl_lora.py first."
        )

    print_header("Prompt")
    print(PROMPT)

    print_header("LoRA")
    print(lora_path)
    print(f"Scale: {LORA_SCALE}")

    pipe = load_sdxl_lora_pipeline(device)

    image = generate_sdxl_image(pipe, device)

    timestamp = get_timestamp()

    output_path = (
        OUTPUT_DIR
        / f"sdxl_lora_{timestamp}.png"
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
            "script": "inference_sdxl_lora.py",
            "base_model": SDXL_BASE_MODEL_NAME,
            "lora_dir": str(SDXL_LORA_DIR),
            "lora_weight": LORA_WEIGHT_NAME,
            "lora_scale": LORA_SCALE,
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

from config import (
    CUDA_ID,
    FLUX_BASE_MODEL_NAME,
    FLUX_LORA_DIR,
    GUIDANCE_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SEED,
    LORA_WEIGHT_NAME,
    FLUX_LORA_SCALE,
    create_dirs,
)

from pipeline_utils import generate_flux_image, load_flux_pipeline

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

    print_header("FLUX LoRA Inference")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    lora_path = (
        FLUX_LORA_DIR
        / LORA_WEIGHT_NAME
    )

    if not lora_path.exists():
        raise FileNotFoundError(
            f"FLUX LoRA weight not found: {lora_path}\n"
            "Run train_flux_lora.py first."
        )

    print_header("Prompt")
    print(PROMPT)

    print_header("LoRA")
    print(lora_path)
    print(f"Scale: {FLUX_LORA_SCALE}")

    pipe = load_flux_pipeline(device, use_lora=True)
    image = generate_flux_image(pipe)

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
            "lora_scale": FLUX_LORA_SCALE,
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

from config import (
    CUDA_ID,
    GUIDANCE_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SEED,
    MERGED_MODEL_DIR,
    create_dirs,
)

from pipeline_utils import generate_sdxl_image, load_merged_sdxl_pipeline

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

    image = generate_sdxl_image(pipe, device)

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

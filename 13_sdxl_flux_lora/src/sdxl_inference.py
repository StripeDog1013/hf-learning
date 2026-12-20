from config import (
    SDXL_BASE_MODEL_NAME,
    CUDA_ID,
    GUIDANCE_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SEED,
    create_dirs,
)

from pipeline_utils import generate_sdxl_image, load_sdxl_base_pipeline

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

    print_header(
        "SDXL Base Inference"
    )

    create_dirs()

    set_seed(SEED)

    device = get_torch_device(
        CUDA_ID
    )

    print_device_info(
        CUDA_ID
    )

    print_header("Prompt")

    print(PROMPT)

    pipe = load_sdxl_base_pipeline(device)

    image = generate_sdxl_image(pipe, device)

    timestamp = get_timestamp()

    image_path = (
        OUTPUT_DIR
        / f"sdxl_base_{timestamp}.png"
    )

    prompt_path = image_path.with_suffix(
        ".txt"
    )

    save_image(
        image,
        image_path,
    )

    save_text(
        PROMPT,
        prompt_path,
    )

    log_path = save_generation_log(
        {
            "script":
                "sdxl_inference.py",

            "model":
                SDXL_BASE_MODEL_NAME,

            "prompt":
                PROMPT,

            "negative_prompt":
                NEGATIVE_PROMPT,

            "height":
                GEN_HEIGHT,

            "width":
                GEN_WIDTH,

            "steps":
                NUM_INFERENCE_STEPS,

            "guidance_scale":
                GUIDANCE_SCALE,

            "seed":
                SEED,

            "output":
                str(image_path),
        },
        OUTPUT_DIR,
    )

    print_header("Saved")

    print(image_path)

    print(log_path)

    clear_cuda_cache()


if __name__ == "__main__":
    main()

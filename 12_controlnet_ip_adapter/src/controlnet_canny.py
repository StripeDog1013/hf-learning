from config import (
    BASE_MODEL_NAME,
    CONTROLNET_CANNY_MODEL,
    CUDA_ID,
    GUIDANCE_SCALE,
    HEIGHT,
    MAX_IMAGE_SIZE,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SEED,
    WIDTH,
    create_dirs,
)

from controlnet_pipeline import generate_image, get_input_image_path, load_pipeline
from device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
)
from image_utils import (
    create_canny_image,
    load_image,
    print_image_info,
    resize_keep_aspect,
    save_image,
)
from utils import (
    get_timestamp,
    print_header,
    save_generation_log,
    save_image_prompt,
    set_seed,
)


def prepare_control_image():
    image_path = get_input_image_path()

    image = load_image(
        image_path
    )

    print_header("Original Image")
    print_image_info(
        image
    )

    image = resize_keep_aspect(
        image,
        MAX_IMAGE_SIZE,
    )

    print_header("Resized Image")
    print_image_info(
        image
    )

    canny_image = create_canny_image(
        image,
        low_threshold=100,
        high_threshold=200,
    )

    print_header("Canny Image")
    print_image_info(
        canny_image
    )

    return image_path, image, canny_image


def main():
    print_header("ControlNet Canny")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    input_path, original_image, canny_image = (
        prepare_control_image()
    )

    timestamp = get_timestamp()

    canny_path = (
        OUTPUT_DIR
        / f"controlnet_canny_input_{timestamp}.png"
    )

    save_image(
        canny_image,
        canny_path,
    )

    pipe = load_pipeline(CONTROLNET_CANNY_MODEL, device)

    generated_image = generate_image(
        pipe=pipe,
        control_image=canny_image,
        device=device,
        conditioning_scale=1.0,
    )

    output_path = (
        OUTPUT_DIR
        / f"controlnet_canny_{timestamp}.png"
    )

    save_image(
        generated_image,
        output_path,
    )

    save_image_prompt(
        output_path,
        PROMPT,
    )

    log_path = save_generation_log(
        {
            "script": "controlnet_canny.py",
            "base_model": BASE_MODEL_NAME,
            "controlnet_model": CONTROLNET_CANNY_MODEL,
            "input_image": str(input_path),
            "canny_image": str(canny_path),
            "output_image": str(output_path),
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": HEIGHT,
            "width": WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "controlnet_conditioning_scale": 1.0,
            "seed": SEED,
        }
    )

    print_header("Saved")
    print(f"Canny : {canny_path}")
    print(f"Image : {output_path}")
    print(f"Log   : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()

from config import (
    BASE_MODEL_NAME,
    CONTROLNET_OPENPOSE_MODEL,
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

from controlnet_aux import OpenposeDetector

from controlnet_pipeline import generate_image, get_input_image_path, load_pipeline
from device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
)
from image_utils import (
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

OPENPOSE_PREPROCESSOR_MODEL = (
    "lllyasviel/ControlNet"
)


def create_openpose_image(
    image,
):

    detector = OpenposeDetector.from_pretrained(
        OPENPOSE_PREPROCESSOR_MODEL
    )

    pose_image = detector(
        image,
        include_body=True,
        include_hand=False,
        include_face=False,
    )

    pose_image = pose_image.resize(
        (WIDTH, HEIGHT)
    )

    return pose_image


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

    image = image.resize(
        (WIDTH, HEIGHT)
    )

    print_header("Resized Image")
    print_image_info(
        image
    )

    pose_image = create_openpose_image(
        image
    )

    print_header("OpenPose Image")
    print_image_info(
        pose_image
    )

    return image_path, image, pose_image


def main():

    print_header("ControlNet OpenPose")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    input_path, original_image, pose_image = (
        prepare_control_image()
    )

    timestamp = get_timestamp()

    pose_path = (
        OUTPUT_DIR
        / f"controlnet_openpose_input_{timestamp}.png"
    )

    save_image(
        pose_image,
        pose_path,
    )

    pipe = load_pipeline(CONTROLNET_OPENPOSE_MODEL, device)

    generated_image = generate_image(
        pipe=pipe,
        control_image=pose_image,
        device=device,
        conditioning_scale=0.9,
    )

    output_path = (
        OUTPUT_DIR
        / f"controlnet_openpose_{timestamp}.png"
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
            "script": "controlnet_openpose.py",
            "base_model": BASE_MODEL_NAME,
            "controlnet_model": CONTROLNET_OPENPOSE_MODEL,
            "openpose_preprocessor_model": OPENPOSE_PREPROCESSOR_MODEL,
            "input_image": str(input_path),
            "pose_image": str(pose_path),
            "output_image": str(output_path),
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": HEIGHT,
            "width": WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "controlnet_conditioning_scale": 0.9,
            "seed": SEED,
        }
    )

    print_header("Saved")
    print(f"Pose  : {pose_path}")
    print(f"Image : {output_path}")
    print(f"Log   : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()

from pathlib import Path

from config import (
    MODEL_NAME,
    CUDA_ID,
    PROMPT,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    GUIDANCE_SCALE,
    WIDTH,
    HEIGHT,
    SEED,
    OUTPUT_DIR,
    OUTPUT_FILE as TEXT_TO_IMAGE_FILE,
)

from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline

from hf_learning.device import (
    create_generator,
    get_device,
    get_torch_dtype,
    print_device_info,
)

from hf_learning.diffusion import load_sd_pipeline, print_generation_settings
from hf_learning.images import load_image as load_rgb_image, save_image

INPUT_IMAGE_PATH = OUTPUT_DIR / TEXT_TO_IMAGE_FILE

OUTPUT_FILE = "image_to_image.png"

STRENGTH = 0.6


def load_image(
    image_path: Path,
    width: int,
    height: int,
):
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Input image not found: {path}"
        )

    image = load_rgb_image(path)

    image = image.resize(
        (width, height),
        resample=Image.LANCZOS,
    )

    return image


def load_image_to_image_pipeline():
    device = get_device(cuda_id=CUDA_ID)
    return load_sd_pipeline(
        StableDiffusionImg2ImgPipeline, MODEL_NAME, device, get_torch_dtype(device)
    )


def generate_image_to_image():
    device = get_device(cuda_id=CUDA_ID)

    print_device_info(cuda_id=CUDA_ID)

    print_generation_settings(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        seed=SEED,
    )

    print(f"Input Image         : {INPUT_IMAGE_PATH}")
    print(f"Strength            : {STRENGTH}")

    init_image = load_image(
        INPUT_IMAGE_PATH,
        WIDTH,
        HEIGHT,
    )

    pipe = load_image_to_image_pipeline()

    generator = create_generator(
        device=device,
        seed=SEED,
    )

    result = pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=init_image,
        strength=STRENGTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=generator,
    )

    image = result.images[0]

    output_path = save_image(image, OUTPUT_DIR / OUTPUT_FILE)

    print("\nImage-to-Image completed.")
    print(f"Output: {output_path}")


def main():
    generate_image_to_image()


if __name__ == "__main__":
    main()

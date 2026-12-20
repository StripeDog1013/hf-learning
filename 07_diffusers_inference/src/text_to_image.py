from config import (
    CUDA_ID,
    GENERATION_KWARGS,
    SEED,
    OUTPUT_DIR,
    OUTPUT_FILE,
)

from hf_learning.device import create_generator, get_device, print_device_info
from hf_learning.diffusion import print_generation_settings
from hf_learning.images import save_image
from load_pipeline import load_text_to_image_pipeline


def generate_image():
    device = get_device(cuda_id=CUDA_ID)

    print_device_info(cuda_id=CUDA_ID)

    print_generation_settings(seed=SEED, **GENERATION_KWARGS)

    pipe = load_text_to_image_pipeline()

    generator = create_generator(device, SEED)
    image = pipe(generator=generator, **GENERATION_KWARGS).images[0]

    output_path = save_image(image, OUTPUT_DIR / OUTPUT_FILE)

    print("\nImage generation completed.")
    print(f"Output: {output_path}")


def main():
    generate_image()


if __name__ == "__main__":
    main()

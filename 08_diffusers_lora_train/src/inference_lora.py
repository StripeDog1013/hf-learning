from config import (
    CUDA_ID,
    GENERATION_KWARGS,
    INFERENCE_SEED,
    SAMPLE_OUTPUT_DIR,
    LORA_OUTPUT_DIR,
)

from hf_learning.device import create_generator, get_device, print_device_info
from hf_learning.diffusion import print_generation_settings
from hf_learning.images import save_image
from load_pipeline import load_lora_pipeline

OUTPUT_FILE = "lora_inference.png"


def generate_with_lora():
    device = get_device(cuda_id=CUDA_ID)

    print_device_info(cuda_id=CUDA_ID)

    print_generation_settings(seed=INFERENCE_SEED, **GENERATION_KWARGS)

    pipe = load_lora_pipeline(
        lora_path=LORA_OUTPUT_DIR,
        lora_scale=1.5,
    )

    generator = create_generator(device, INFERENCE_SEED)
    image = pipe(generator=generator, **GENERATION_KWARGS).images[0]

    output_path = save_image(image, SAMPLE_OUTPUT_DIR / OUTPUT_FILE)

    print("\nLoRA inference completed.")
    print(f"Output: {output_path}")


def main():
    generate_with_lora()


if __name__ == "__main__":
    main()

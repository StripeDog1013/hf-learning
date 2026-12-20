from pathlib import Path

from diffusers import DiffusionPipeline

from hf_learning.device import get_torch_device, get_torch_dtype
from hf_learning.images import save_image

MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def main() -> None:
    print("=== Stable Diffusion Check ===")

    device = get_torch_device()
    print(f"Using device: {device.type.upper()}")

    pipe = DiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=get_torch_dtype(device.type),
    )

    pipe = pipe.to(device)

    prompt = "a cute cream-colored cat with blue eyes, sitting on a wooden chair"

    image = pipe(
        prompt,
        num_inference_steps=20,
    ).images[0]

    output_path = Path(__file__).resolve().parent.parent / "outputs" / "sd_test.png"
    save_image(image, output_path)

    print(f"Image saved to: {output_path}")


if __name__ == "__main__":
    main()

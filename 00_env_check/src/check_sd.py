from pathlib import Path

import torch
from diffusers import DiffusionPipeline

MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def main() -> None:
    print("=== Stable Diffusion Check ===")

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
        print("Using device: CUDA")
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
        print("Using device: MPS")
    else:
        device = "cpu"
        dtype = torch.float32
        print("Using device: CPU")

    pipe = DiffusionPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
    )

    pipe = pipe.to(device)

    prompt = "a cute cream-colored cat with blue eyes, sitting on a wooden chair"

    image = pipe(
        prompt,
        num_inference_steps=20,
    ).images[0]

    output_path = Path(__file__).resolve().parent.parent / "outputs" / "sd_test.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)

    print(f"Image saved to: {output_path}")


if __name__ == "__main__":
    main()

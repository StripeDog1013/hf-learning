from config import CUDA_ID, MODEL_NAME

from diffusers import StableDiffusionPipeline

from hf_learning.device import get_device, get_torch_dtype
from hf_learning.diffusion import load_sd_pipeline


def load_text_to_image_pipeline():
    device = get_device(CUDA_ID)
    return load_sd_pipeline(
        StableDiffusionPipeline, MODEL_NAME, device, get_torch_dtype(device)
    )


def main():
    pipe = load_text_to_image_pipeline()
    print("===============================")
    print("Pipeline loaded successfully.")
    print(f"type:{type(pipe)}")


if __name__ == "__main__":
    main()

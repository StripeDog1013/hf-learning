"""Canny、Depth、OpenPose が共通で使う SDXL ControlNet の処理。"""

from config import (
    BASE_MODEL_NAME,
    CONTROLNET_OPENPOSE_MODEL,
    GUIDANCE_SCALE,
    HEIGHT,
    IMAGE_DIR,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    PROMPT,
    SEED,
    WIDTH,
)

import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from diffusers.utils import is_xformers_available


def get_input_image_path():
    image_path = IMAGE_DIR / "sample.jpg"
    if not image_path.is_file():
        raise FileNotFoundError(f"Please place an image at {image_path}")
    return image_path


def load_pipeline(model_name: str, device: torch.device):
    use_fp16 = device.type == "cuda"
    dtype = torch.float16 if use_fp16 else torch.float32
    # OpenPose は fp16 版のみ配布。CPU と MPS では単精度に変換して使う。
    controlnet = ControlNetModel.from_pretrained(
        model_name,
        torch_dtype=dtype,
        variant="fp16" if use_fp16 or model_name == CONTROLNET_OPENPOSE_MODEL else None,
        use_safetensors=True,
    )
    pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
        BASE_MODEL_NAME,
        controlnet=controlnet,
        torch_dtype=dtype,
        variant="fp16" if use_fp16 else None,
        use_safetensors=True,
    )
    pipe.to(device)

    if use_fp16 and is_xformers_available():
        pipe.enable_xformers_memory_efficient_attention()

    return pipe


def generate_image(pipe, control_image, device: torch.device, conditioning_scale: float):
    generator = torch.Generator(device=device).manual_seed(SEED)
    return pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE_PROMPT,
        image=control_image,
        height=HEIGHT,
        width=WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        controlnet_conditioning_scale=conditioning_scale,
        generator=generator,
    ).images[0]

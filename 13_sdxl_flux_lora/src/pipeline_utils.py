import torch
from diffusers import StableDiffusionXLPipeline, FluxPipeline

from config import (
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    LORA_WEIGHT_NAME,
    MERGED_MODEL_DIR,
)

from utils import print_header


def get_dtype(
    device: torch.device,
) -> torch.dtype:

    if device.type == "cuda":
        return torch.float16

    return torch.float32


def enable_xformers_safely(
    pipe,
):

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print_header("xFormers enabled.")
    except Exception as e:
        print_header(f"xFormers disabled: {e}")


def move_sdxl_components_to_device(
    pipe,
    device: torch.device,
):

    pipe.to(device)

    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)
    pipe.unet.to(device)
    pipe.vae.to(device)

    return pipe


def load_sdxl_base_pipeline(
    device: torch.device,
):
    dtype = get_dtype(device)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        SDXL_BASE_MODEL_NAME,
        torch_dtype=dtype,
        variant=(
            "fp16"
            if device.type == "cuda"
            else None
        ),
        use_safetensors=True,
    )

    pipe = move_sdxl_components_to_device(
        pipe,
        device,
    )

    enable_xformers_safely(pipe)

    return pipe


def load_sdxl_lora_pipeline(
    device: torch.device,
    lora_scale: float = 0.8,
):
    pipe = load_sdxl_base_pipeline(
        device
    )

    pipe.load_lora_weights(
        SDXL_LORA_DIR,
        weight_name=LORA_WEIGHT_NAME,
    )

    pipe.fuse_lora(
        lora_scale=lora_scale,
    )

    return pipe


def load_merged_sdxl_pipeline(
    device: torch.device,
):
    dtype = get_dtype(device)

    pipe = StableDiffusionXLPipeline.from_pretrained(
        MERGED_MODEL_DIR,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    pipe = move_sdxl_components_to_device(
        pipe,
        device,
    )

    enable_xformers_safely(pipe)

    return pipe

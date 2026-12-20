"""SDXL と FLUX の推論で使用するパイプラインと生成設定。"""

from config import (
    FLUX_BASE_MODEL_NAME,
    FLUX_LORA_DIR,
    FLUX_LORA_SCALE,
    GEN_HEIGHT,
    GEN_WIDTH,
    GUIDANCE_SCALE,
    LORA_SCALE,
    LORA_WEIGHT_NAME,
    MERGED_MODEL_DIR,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    PROMPT,
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    SEED,
)

import torch
from diffusers import FluxPipeline, StableDiffusionXLPipeline
from diffusers.utils import is_xformers_available


def _load_sdxl(model, device: torch.device, *, variant=None):
    pipe = StableDiffusionXLPipeline.from_pretrained(
        model,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        variant=variant,
        use_safetensors=True,
    )
    pipe.to(device)
    if device.type == "cuda" and is_xformers_available():
        pipe.enable_xformers_memory_efficient_attention()
    return pipe


def load_sdxl_base_pipeline(device: torch.device):
    variant = "fp16" if device.type == "cuda" else None
    return _load_sdxl(SDXL_BASE_MODEL_NAME, device, variant=variant)


def load_sdxl_lora_pipeline(device: torch.device, lora_scale: float = LORA_SCALE):
    pipe = load_sdxl_base_pipeline(device)
    pipe.load_lora_weights(SDXL_LORA_DIR, weight_name=LORA_WEIGHT_NAME)
    pipe.fuse_lora(lora_scale=lora_scale)
    return pipe


def load_merged_sdxl_pipeline(device: torch.device):
    return _load_sdxl(MERGED_MODEL_DIR, device)


def generate_sdxl_image(
    pipe, device: torch.device, prompt: str = PROMPT, seed: int = SEED
):
    return pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        height=GEN_HEIGHT,
        width=GEN_WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=torch.Generator(device=device).manual_seed(seed),
    ).images[0]


def load_flux_pipeline(device: torch.device, *, use_lora: bool = False):
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    pipe = FluxPipeline.from_pretrained(
        FLUX_BASE_MODEL_NAME,
        torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
    )
    if use_lora:
        pipe.load_lora_weights(FLUX_LORA_DIR, weight_name=LORA_WEIGHT_NAME)
        pipe.fuse_lora(lora_scale=FLUX_LORA_SCALE)

    if device.type == "cuda":
        pipe.enable_model_cpu_offload(device=device)
        pipe.vae.enable_slicing()
        pipe.vae.enable_tiling()
    else:
        pipe.to(device)

    return pipe


def generate_flux_image(pipe):
    return pipe(
        prompt=PROMPT,
        height=GEN_HEIGHT,
        width=GEN_WIDTH,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        generator=torch.Generator(device="cpu").manual_seed(SEED),
    ).images[0]

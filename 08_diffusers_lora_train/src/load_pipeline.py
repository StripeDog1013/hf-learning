from config import CUDA_ID, LORA_OUTPUT_DIR, LORA_WEIGHT_NAME, MODEL_NAME

import torch
from diffusers import StableDiffusionPipeline

from hf_learning.device import get_device
from hf_learning.diffusion import load_sd_pipeline

# 半精度で学習すると loss が NaN になるため、推論も学習も単精度に揃える。
DTYPE = torch.float32


def load_base_pipeline():
    return load_sd_pipeline(
        StableDiffusionPipeline, MODEL_NAME, get_device(CUDA_ID), DTYPE
    )


def load_lora_pipeline(
    lora_path=LORA_OUTPUT_DIR,
    lora_scale=1.0,
):
    pipe = load_base_pipeline()

    print(f"Loading LoRA weights: {lora_path}")

    pipe.load_lora_weights(
        lora_path,
        weight_name=LORA_WEIGHT_NAME,
    )

    pipe.fuse_lora(
        lora_scale=lora_scale,
    )

    return pipe


def freeze_parameters(module):
    for param in module.parameters():
        param.requires_grad = False


def prepare_train_components():
    device = get_device(cuda_id=CUDA_ID)
    pipe = load_sd_pipeline(
        StableDiffusionPipeline, MODEL_NAME, device, DTYPE, attention_slicing=False
    )

    freeze_parameters(pipe.vae)
    freeze_parameters(pipe.text_encoder)

    pipe.unet.train()

    return {
        "pipe": pipe,
        "vae": pipe.vae,
        "text_encoder": pipe.text_encoder,
        "tokenizer": pipe.tokenizer,
        "unet": pipe.unet,
        "noise_scheduler": pipe.scheduler,
        "device": device,
        "torch_dtype": DTYPE,
    }


def main():
    pipe = load_base_pipeline()

    print("\nPipeline loaded successfully.")
    print(type(pipe))

    components = prepare_train_components()

    print("\nTraining components loaded.")
    print(f"UNet Training Mode: {components['unet'].training}")


if __name__ == "__main__":
    main()

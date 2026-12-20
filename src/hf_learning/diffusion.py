"""Stable Diffusion と SDXL のパイプライン、LoRA 設定、推論速度の計測。"""

from pathlib import Path
import time

import torch

from .device import create_generator, sync_device
from .images import save_image


def load_sd_pipeline(
    pipeline_class,
    model_name: str,
    device: str,
    dtype: torch.dtype,
    *,
    attention_slicing: bool = True,
):
    print(f"Loading pipeline: {model_name}")
    print(f"Device: {device}")
    print(f"dtype : {dtype}")
    pipe = pipeline_class.from_pretrained(
        model_name,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    if attention_slicing and device.startswith("cuda"):
        pipe.enable_attention_slicing()
    return pipe


def load_sdxl_pipeline(
    pipeline_class,
    model_path: str | Path,
    device: torch.device,
    *,
    use_fp16_variant: bool = True,
    **kwargs,
):
    """CUDA では半精度を使い、マージ済みモデルは通常のファイル名で読む。"""
    from diffusers.utils import is_xformers_available

    cuda = device.type == "cuda"
    pipe = pipeline_class.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if cuda else torch.float32,
        variant="fp16" if cuda and use_fp16_variant else None,
        use_safetensors=True,
        **kwargs,
    )
    pipe.to(device)
    if cuda and is_xformers_available():
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except (ImportError, RuntimeError, ValueError) as error:
            print(f"xFormers not enabled: {error}")
    return pipe


def build_unet_lora_config(rank: int, alpha: int, dropout: float):
    from peft import LoraConfig

    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )


def print_generation_settings(
    prompt: str,
    negative_prompt: str,
    num_inference_steps: int,
    guidance_scale: float,
    seed: int,
    width: int | None = None,
    height: int | None = None,
) -> None:
    print("\n=== Generation Settings ===")
    print(f"Prompt              : {prompt}")
    print(f"Negative Prompt     : {negative_prompt}")
    if width is not None and height is not None:
        print(f"Size                : {width} x {height}")
    print(f"Steps               : {num_inference_steps}")
    print(f"Guidance Scale      : {guidance_scale}")
    print(f"Seed                : {seed}")


def benchmark_pipeline(
    name: str,
    pipe,
    device: str,
    *,
    seed: int,
    output_path: Path,
    generation_kwargs: dict,
    num_runs: int = 5,
    warmup_runs: int = 1,
) -> dict:
    if num_runs <= 0 or warmup_runs < 0:
        raise ValueError("num_runs must be positive and warmup_runs non-negative")

    def generate_once(index: int):
        generator = create_generator(device, seed + index)
        return pipe(generator=generator, **generation_kwargs).images[0]

    print(f"\n=== Benchmark: {name} ===")
    for i in range(warmup_runs):
        generate_once(i)
        sync_device(device)
        print(f"Warmup {i + 1}/{warmup_runs} completed")

    times = []
    for i in range(num_runs):
        sync_device(device)
        start = time.perf_counter()
        last_image = generate_once(i)
        sync_device(device)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        print(f"Run {i + 1}/{num_runs}: {elapsed:.3f} sec")

    save_image(last_image, output_path)
    average = sum(times) / len(times)
    print(f"\n{name} Result")
    print(f"Average    : {average:.3f} sec/image")
    print(f"Min        : {min(times):.3f} sec/image")
    print(f"Max        : {max(times):.3f} sec/image")
    print(f"Last Image : {output_path}")
    return {"name": name, "average": average, "min": min(times), "max": max(times)}

"""PyTorch のデバイス選択、乱数、メモリ使用量の確認。"""

import random

import numpy as np
import torch


def get_device(cuda_id: int = 0) -> str:
    """CUDA_VISIBLE_DEVICES 適用後の論理 GPU 番号を使う。"""
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        if not 0 <= cuda_id < count:
            raise ValueError(
                f"Invalid cuda_id={cuda_id}. Available range: 0 - {count - 1}"
            )
        return f"cuda:{cuda_id}"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_torch_device(cuda_id: int = 0) -> torch.device:
    return torch.device(get_device(cuda_id))


def get_torch_dtype(device: str) -> torch.dtype:
    """Stable Diffusion の推論では CUDA と MPS で半精度を使う。"""
    if device.startswith("cuda") or device == "mps":
        return torch.float16
    return torch.float32


def print_device_info(cuda_id: int = 0) -> None:
    device = get_device(cuda_id)
    print("\n=== Device Information ===")
    print(f"Selected Device: {device}")
    if device.startswith("cuda"):
        props = torch.cuda.get_device_properties(cuda_id)
        print(f"CUDA Version : {torch.version.cuda}")
        print(f"GPU Count    : {torch.cuda.device_count()}")
        print(f"GPU Name     : {torch.cuda.get_device_name(cuda_id)}")
        print(f"VRAM         : {props.total_memory / 1024**3:.2f} GB")
    elif device == "mps":
        print("Apple Metal Performance Shaders (MPS)")
    else:
        print("CPU")


def print_gpu_list() -> None:
    if not torch.cuda.is_available():
        print("CUDA not available")
        return

    print("\n=== GPU List ===")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(
            f"[{i}] {torch.cuda.get_device_name(i)} ({props.total_memory / 1024**3:.2f} GB)"
        )


def get_vram_usage(device: str) -> tuple[float, float]:
    if not device.startswith("cuda"):
        return 0.0, 0.0
    return (
        torch.cuda.memory_allocated(device) / 1024**3,
        torch.cuda.memory_reserved(device) / 1024**3,
    )


def print_memory_usage(cuda_id: int = 0) -> None:
    if torch.cuda.is_available():
        allocated, reserved = get_vram_usage(get_device(cuda_id))
        print(f"Allocated: {allocated:.2f} GB")
        print(f"Reserved : {reserved:.2f} GB")


def sync_device(device: str | torch.device) -> None:
    """ベンチマークで計測対象のデバイスの処理完了を待つ。"""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def clear_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed: int = 42, *, deterministic_cudnn: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CUDA、MPS を含む全デバイスに適用
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_generator(device: str, seed: int) -> torch.Generator:
    # Diffusers では MPS にも CPU の Generator を渡す。
    generator_device = device if device.startswith("cuda") else "cpu"
    return torch.Generator(device=generator_device).manual_seed(seed)


if __name__ == "__main__":
    print_gpu_list()
    print_device_info()
    print_memory_usage()

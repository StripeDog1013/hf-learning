from config import CUDA_ID, GENERATION_KWARGS, OUTPUT_DIR, SEED
from hf_learning.device import get_device, print_device_info
from hf_learning.diffusion import benchmark_pipeline, print_generation_settings
from load_pipeline import load_text_to_image_pipeline


def main() -> None:
    device = get_device(CUDA_ID)
    print_device_info(CUDA_ID)
    print_generation_settings(seed=SEED, **GENERATION_KWARGS)
    pipe = load_text_to_image_pipeline()
    benchmark_pipeline(
        "text-to-image",
        pipe,
        device,
        seed=SEED,
        output_path=OUTPUT_DIR / "benchmark_last.png",
        generation_kwargs=GENERATION_KWARGS,
    )


if __name__ == "__main__":
    main()

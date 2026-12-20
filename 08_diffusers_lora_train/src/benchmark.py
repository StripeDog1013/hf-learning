from config import (
    CUDA_ID,
    GENERATION_KWARGS,
    INFERENCE_SEED,
    LORA_OUTPUT_DIR,
    SAMPLE_OUTPUT_DIR,
)
from hf_learning.device import clear_cuda_cache, get_device, print_device_info
from hf_learning.diffusion import benchmark_pipeline, print_generation_settings
from load_pipeline import load_base_pipeline, load_lora_pipeline


def main() -> None:
    device = get_device(CUDA_ID)
    print_device_info(CUDA_ID)
    print_generation_settings(seed=INFERENCE_SEED, **GENERATION_KWARGS)

    results = []
    for name in ("base", "lora"):
        if name == "base":
            pipe = load_base_pipeline()
        else:
            pipe = load_lora_pipeline(lora_path=LORA_OUTPUT_DIR, lora_scale=1.0)
        result = benchmark_pipeline(
            name,
            pipe,
            device,
            seed=INFERENCE_SEED,
            output_path=SAMPLE_OUTPUT_DIR / f"benchmark_{name}.png",
            generation_kwargs=GENERATION_KWARGS,
        )
        results.append(result)
        del pipe
        clear_cuda_cache()

    print("\n=== Benchmark Summary ===")

    for result in results:
        print(
            f"{result['name']:>6}: "
            f"{result['average']:.3f} sec/image "
            f"(min={result['min']:.3f}, "
            f"max={result['max']:.3f})"
        )


if __name__ == "__main__":
    main()

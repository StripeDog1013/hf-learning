from config import (
    CUDA_ID,
    MERGED_MODEL_DIR,
    LORA_WEIGHT_NAME,
    MERGE_LORA_SCALE,
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    create_dirs,
)

from pipeline_utils import load_sdxl_lora_pipeline

from device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
)
from utils import (
    print_header,
    save_json,
)


def main():

    print_header("Merge SDXL LoRA")

    create_dirs()

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    lora_path = (
        SDXL_LORA_DIR
        / LORA_WEIGHT_NAME
    )

    if not lora_path.exists():
        raise FileNotFoundError(
            f"LoRA weight not found: {lora_path}\n"
            "Please run train_sdxl_lora.py first."
        )

    print_header("LoRA")
    print(lora_path)
    print(f"Scale: {MERGE_LORA_SCALE}")

    pipe = load_sdxl_lora_pipeline(device, lora_scale=MERGE_LORA_SCALE)
    pipe.unload_lora_weights()

    MERGED_MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pipe.save_pretrained(
        MERGED_MODEL_DIR,
        safe_serialization=True,
    )

    save_json(
        {
            "script": "merge_lora.py",
            "base_model": SDXL_BASE_MODEL_NAME,
            "lora_dir": str(SDXL_LORA_DIR),
            "lora_weight": LORA_WEIGHT_NAME,
            "lora_scale": MERGE_LORA_SCALE,
            "merged_model_dir": str(MERGED_MODEL_DIR),
        },
        MERGED_MODEL_DIR / "merge_log.json",
    )

    print_header("Saved")
    print(f"Merged model: {MERGED_MODEL_DIR}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()

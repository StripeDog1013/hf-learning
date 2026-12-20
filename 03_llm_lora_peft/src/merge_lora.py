from config import CUDA_ID, OUTPUT_DIR
from hf_learning.device import get_device, print_device_info
from hf_learning.training import print_model_info
from load_model import load_lora_model
from lora_config import print_lora_status

MERGED_MODEL_PATH = f"{OUTPUT_DIR}/merged_model"


def merge_lora():
    tokenizer, lora_model = load_lora_model()

    print("\n=== Before Merge ===")
    print_model_info(lora_model)
    print_lora_status(lora_model)

    print("\nMerging LoRA adapter into base model...")

    merged_model = lora_model.merge_and_unload()

    merged_model.to(get_device(CUDA_ID))
    merged_model.eval()

    print("\n=== After Merge ===")
    print_model_info(merged_model)
    print_lora_status(merged_model)

    print(f"\nSaving merged model to: {MERGED_MODEL_PATH}")

    merged_model.save_pretrained(MERGED_MODEL_PATH)
    tokenizer.save_pretrained(MERGED_MODEL_PATH)

    print("\nMerge completed.")


def main() -> None:
    print_device_info(cuda_id=CUDA_ID)

    merge_lora()


if __name__ == "__main__":
    main()

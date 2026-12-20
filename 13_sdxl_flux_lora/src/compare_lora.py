from config import OUTPUT_DIR, create_dirs
from hf_learning.images import make_comparison_grid, save_image
from hf_learning.utils import get_timestamp, print_header

TARGETS = [
    ("SDXL Base", "sdxl_base_"),
    ("SDXL LoRA", "sdxl_lora_"),
    ("Merged LoRA", "merged_sdxl_lora_"),
    ("FLUX Base", "flux_base_"),
    ("FLUX LoRA", "flux_lora_"),
]


def main() -> None:
    print_header("Compare LoRA Results")
    create_dirs()
    grid = make_comparison_grid(OUTPUT_DIR, TARGETS)
    output_path = OUTPUT_DIR / f"compare_lora_{get_timestamp()}.png"
    save_image(grid, output_path)
    print_header("Saved")
    print(output_path)


if __name__ == "__main__":
    main()

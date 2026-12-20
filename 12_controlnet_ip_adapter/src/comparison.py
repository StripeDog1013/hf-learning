from config import OUTPUT_DIR, create_dirs
from hf_learning.images import make_comparison_grid, save_image
from hf_learning.utils import get_timestamp, print_header

TARGETS = [
    ("sdxl_txt2img", "sdxl_txt2img_"),
    ("controlnet_canny", "controlnet_canny_"),
    ("controlnet_depth", "controlnet_depth_"),
    ("controlnet_openpose", "controlnet_openpose_"),
    ("ip_adapter", "ip_adapter_"),
]


def main() -> None:
    print_header("Comparison")
    create_dirs()
    grid = make_comparison_grid(OUTPUT_DIR, TARGETS)
    output_path = OUTPUT_DIR / f"comparison_{get_timestamp()}.png"
    save_image(grid, output_path)
    print_header("Saved")
    print(output_path)


if __name__ == "__main__":
    main()

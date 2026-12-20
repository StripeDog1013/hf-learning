"""Pillow 画像の読み書きと生成結果の比較。"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .utils import create_directories, save_text


def list_image_files(image_dir: Path, extensions: tuple[str, ...]) -> list[Path]:
    return sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )


def load_image(image_path: str | Path) -> Image.Image:
    with Image.open(image_path) as image:
        return image.convert("RGB")


def save_image(
    image: Image.Image, path: str | Path, *, prompt: str | None = None
) -> Path:
    path = Path(path)
    create_directories(path.parent)
    image.save(path)
    if prompt is not None:
        save_text(prompt, path.with_suffix(".txt"))
    return path


def resize_keep_aspect(image: Image.Image, max_size: int) -> Image.Image:
    result = image.copy()
    result.thumbnail((max_size, max_size))
    return result


def print_image_info(image: Image.Image) -> None:
    print("\n=== Image Information ===")
    print(f"Width  : {image.width}")
    print(f"Height : {image.height}")
    print(f"Mode   : {image.mode}")


def find_latest_image(output_dir: Path, prefix: str) -> Path | None:
    return max(
        output_dir.glob(f"{prefix}*.png"),
        key=lambda path: path.stat().st_mtime,
        default=None,
    )


def make_comparison_grid(
    output_dir: Path,
    targets: list[tuple[str, str]],
    image_size: tuple[int, int] = (384, 384),
) -> Image.Image:
    """各 (ラベル, ファイル名の接頭辞) に合う最新の画像を横に並べる。"""
    items = []
    for label, prefix in targets:
        path = find_latest_image(output_dir, prefix)
        if path is None:
            print(f"Not found: {prefix}*.png")
            continue
        print(f"Found {label}: {path.name}")
        items.append((label, path))
    if not items:
        raise RuntimeError("No images found for comparison.")

    width, height = image_size
    label_height = 40
    grid = Image.new("RGB", (width * len(items), height + label_height), "white")
    draw = ImageDraw.Draw(grid)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    for i, (label, path) in enumerate(items):
        x = i * width
        draw.text((x + 10, 10), label, fill="black", font=font)
        grid.paste(load_image(path).resize(image_size), (x, label_height))
    return grid

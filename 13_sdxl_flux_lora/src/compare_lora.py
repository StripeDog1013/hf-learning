from pathlib import Path

from PIL import (
    Image,
    ImageDraw,
    ImageFont,
)

from config import (
    OUTPUT_DIR,
    create_dirs,
)

from utils import (
    get_timestamp,
    print_header,
)


TARGETS = [
    {
        "label": "SDXL Base",
        "prefix": "sdxl_base_",
    },
    {
        "label": "SDXL LoRA",
        "prefix": "sdxl_lora_",
    },
    {
        "label": "Merged LoRA",
        "prefix": "merged_sdxl_lora_",
    },
    {
        "label": "FLUX Base",
        "prefix": "flux_base_",
    },
    {
        "label": "FLUX LoRA",
        "prefix": "flux_lora_",
    },
]


def find_latest_image(
    prefix: str,
) -> Path | None:

    files = sorted(
        OUTPUT_DIR.glob(f"{prefix}*.png"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    if len(files) == 0:
        return None

    return files[0]


def resize_image(
    image: Image.Image,
    size: tuple[int, int],
) -> Image.Image:

    return image.resize(size)


def add_label(
    image: Image.Image,
    label: str,
    label_height: int = 40,
) -> Image.Image:

    width, height = image.size

    canvas = Image.new(
        "RGB",
        (width, height + label_height),
        "white",
    )

    canvas.paste(
        image,
        (0, label_height),
    )

    draw = ImageDraw.Draw(canvas)

    try:
        font = ImageFont.truetype(
            "arial.ttf",
            18,
        )
    except Exception:
        font = ImageFont.load_default()

    draw.text(
        (10, 10),
        label,
        fill="black",
        font=font,
    )

    return canvas


def make_grid(
    items: list[tuple[str, Image.Image]],
    image_size: tuple[int, int] = (384, 384),
) -> Image.Image:

    labeled_images = []

    for label, image in items:

        image = resize_image(
            image,
            image_size,
        )

        image = add_label(
            image,
            label,
        )

        labeled_images.append(image)

    total_width = sum(
        image.width
        for image in labeled_images
    )

    max_height = max(
        image.height
        for image in labeled_images
    )

    grid = Image.new(
        "RGB",
        (total_width, max_height),
        "white",
    )

    x = 0

    for image in labeled_images:

        grid.paste(
            image,
            (x, 0),
        )

        x += image.width

    return grid


def main():

    print_header("Compare LoRA Results")

    create_dirs()

    items = []

    for target in TARGETS:

        path = find_latest_image(
            target["prefix"]
        )

        if path is None:
            print(
                f"Skip: {target['label']} "
                f"({target['prefix']}*.png not found)"
            )
            continue

        print(
            f"Found: {target['label']} -> {path.name}"
        )

        image = Image.open(path).convert("RGB")

        items.append(
            (
                target["label"],
                image,
            )
        )

    if len(items) == 0:
        raise RuntimeError(
            "No images found for comparison."
        )

    grid = make_grid(
        items
    )

    output_path = (
        OUTPUT_DIR
        / f"compare_lora_{get_timestamp()}.png"
    )

    grid.save(output_path)

    print_header("Saved")
    print(output_path)


if __name__ == "__main__":
    main()
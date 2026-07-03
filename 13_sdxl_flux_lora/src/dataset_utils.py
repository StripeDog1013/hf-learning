import random
from pathlib import Path

from PIL import Image

from config import (
    CAPTION_DIR,
    DEFAULT_CAPTION,
    IMAGE_DIR,
    IMAGE_EXTENSIONS,
    VALID_RATIO,
)
from utils import (
    load_text,
    save_json,
)


def list_image_files(
    image_dir: Path = IMAGE_DIR,
) -> list[Path]:

    image_files = []

    for file_path in sorted(
        image_dir.iterdir()
    ):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() in IMAGE_EXTENSIONS:
            image_files.append(file_path)

    return image_files


def get_caption_path(
    image_path: Path,
    caption_dir: Path = CAPTION_DIR,
) -> Path:

    return caption_dir / f"{image_path.stem}.txt"


def load_caption(
    image_path: Path,
    caption_dir: Path = CAPTION_DIR,
) -> str:

    caption_path = get_caption_path(
        image_path=image_path,
        caption_dir=caption_dir,
    )

    if not caption_path.exists():
        return DEFAULT_CAPTION

    caption = load_text(
        caption_path
    ).strip()

    if not caption:
        return DEFAULT_CAPTION

    return caption


def validate_image(
    image_path: Path,
) -> bool:

    try:
        with Image.open(image_path) as image:
            image.verify()

        return True

    except Exception:
        return False


def build_dataset_items(
    image_dir: Path = IMAGE_DIR,
    caption_dir: Path = CAPTION_DIR,
) -> list[dict]:

    items = []

    image_files = list_image_files(
        image_dir
    )

    for image_path in image_files:

        if not validate_image(
            image_path
        ):
            print(
                f"Skip invalid image: {image_path}"
            )
            continue

        caption = load_caption(
            image_path=image_path,
            caption_dir=caption_dir,
        )

        items.append(
            {
                "image": str(image_path),
                "caption": caption,
            }
        )

    return items


def split_dataset(
    items: list[dict],
    valid_ratio: float = VALID_RATIO,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:

    if not items:
        return [], []

    shuffled = items.copy()

    random.seed(seed)

    random.shuffle(shuffled)

    valid_size = int(
        len(shuffled) * valid_ratio
    )

    valid_items = shuffled[
        :valid_size
    ]

    train_items = shuffled[
        valid_size:
    ]

    return train_items, valid_items


def save_dataset_files(
    train_items: list[dict],
    valid_items: list[dict],
    output_dir: Path,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train_path = output_dir / "train.json"
    valid_path = output_dir / "valid.json"

    save_json(
        train_items,
        train_path,
    )

    save_json(
        valid_items,
        valid_path,
    )

    return train_path, valid_path


def main():

    from config import (
        DATASET_DIR,
        SEED,
        create_dirs,
    )
    from utils import print_header

    print_header("Build LoRA Dataset")

    create_dirs()

    items = build_dataset_items()

    print(
        f"Total items: {len(items)}"
    )

    train_items, valid_items = split_dataset(
        items=items,
        valid_ratio=VALID_RATIO,
        seed=SEED,
    )

    print(
        f"Train items: {len(train_items)}"
    )

    print(
        f"Valid items: {len(valid_items)}"
    )

    train_path, valid_path = save_dataset_files(
        train_items=train_items,
        valid_items=valid_items,
        output_dir=DATASET_DIR,
    )

    print(f"Saved train: {train_path}")
    print(f"Saved valid: {valid_path}")


if __name__ == "__main__":
    main()
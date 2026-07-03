import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def print_header(
    title: str,
):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def get_timestamp() -> str:

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def set_seed(
    seed: int,
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def save_json(
    data,
    file_path: Path,
):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with file_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
        )


def load_json(
    file_path: Path,
):

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_text(
    text: str,
    file_path: Path,
):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with file_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        f.write(text)


def load_text(
    file_path: Path,
) -> str:

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return f.read()


def save_image(
    image,
    file_path: Path,
):

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image.save(file_path)


def save_generation_log(
    log_data,
    output_dir: Path,
):

    log_path = (
        output_dir
        / f"generation_log_{get_timestamp()}.json"
    )

    save_json(
        log_data,
        log_path,
    )

    return log_path


def save_training_log(
    log_data,
    output_dir: Path,
):

    log_path = (
        output_dir
        / f"training_log_{get_timestamp()}.json"
    )

    save_json(
        log_data,
        log_path,
    )

    return log_path
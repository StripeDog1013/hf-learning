import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def print_header(title: str):

    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def get_timestamp():

    return datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def set_seed(seed: int):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(
    data,
    path: Path,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=4,
        )


def load_json(
    path: Path,
):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


def save_training_log(
    log_data,
    output_dir: Path,
):

    path = (
        output_dir
        / f"training_log_{get_timestamp()}.json"
    )

    save_json(
        log_data,
        path,
    )

    return path


def save_generation_log(
    log_data,
    output_dir: Path,
):

    path = (
        output_dir
        / f"generation_log_{get_timestamp()}.json"
    )

    save_json(
        log_data,
        path,
    )

    return path


def save_text(
    text: str,
    path: Path,
):

    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:

        f.write(text)


def load_text(
    path: Path,
):

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as f:

        return f.read()


def print_dict(
    dictionary,
):

    for key, value in dictionary.items():
        print(f"{key}: {value}")
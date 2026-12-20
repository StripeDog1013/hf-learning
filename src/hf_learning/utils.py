"""各章の設定や機械学習ライブラリに依存しない入出力処理。"""

import json
from datetime import datetime
from pathlib import Path


def create_directories(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def print_header(title: str) -> None:
    line = "=" * 60
    print(f"\n{line}\n{title}\n{line}")


def get_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data, file_path: Path, *, indent: int = 2) -> None:
    create_directories(file_path.parent)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def load_json(file_path: Path):
    with file_path.open(encoding="utf-8") as f:
        return json.load(f)


def save_text(text: str, file_path: Path) -> None:
    create_directories(file_path.parent)
    file_path.write_text(text, encoding="utf-8")


def load_text(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8")


def save_log(data, output_dir: Path, *, prefix: str) -> Path:
    path = output_dir / f"{prefix}_{get_timestamp()}.json"
    save_json(data, path)
    return path

"""モデルやデータを取得せずに各セクションのインポートと基本設定を検査する。"""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent


def check_faiss() -> None:
    # macOS の OpenMP 競合はインポートだけでは検出できない。
    import torch

    from faiss_index import build_faiss_index, search_faiss_index
    from utils import split_text

    assert split_text("abcdef", 4, 2) == ["abcd", "cdef"]
    embeddings = torch.eye(3).numpy()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "index.faiss"
        build_faiss_index(path, embeddings)
        scores, indices = search_faiss_index(path, embeddings[1:2], 1)
        assert indices.item() == 1 and scores.item() == 1.0


def check_section(section: Path) -> None:
    src = section / "src"
    sys.path.insert(0, str(src))
    scripts = sorted(src.glob("*.py"))
    if not scripts:
        raise FileNotFoundError(src)

    for script in scripts:
        module = importlib.import_module(script.stem)
        if Path(module.__file__).resolve() != script:
            raise ImportError(f"{script} loaded from {module.__file__}")

    number = int(section.name[:2])
    if 2 <= number <= 13:
        import config

        assert config.ROOT_DIR == section
        assert Path(config.OUTPUT_DIR).parent == section

    if 2 <= number <= 6:
        training = importlib.import_module("train_lora" if number == 3 else "train")
        args = training.build_training_args()
        assert Path(args.output_dir) == section / "checkpoints"
        assert Path(config.LOG_DIR) == section / "logs"
        assert args.warmup_steps == config.WARMUP_RATIO
    elif number == 9:
        check_faiss()
    elif number == 13:
        import train_dreambooth_lora_flux
        import train_flux_lora

        command = train_flux_lora.build_command()
        assert command[:3] == [sys.executable, "-m", "accelerate.commands.launch"]
        assert Path(command[3]).is_file()
        args = train_dreambooth_lora_flux.parse_args(command[4:])
        assert args.rank == config.LORA_RANK
        assert Path(args.instance_data_dir) == config.IMAGE_DIR

    print(f"OK  {section.name} ({len(scripts)} files)")


def main() -> None:
    # config / device / utils などの同名モジュールをセクション間で共有しない。
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    for number in range(14):
        (section,) = ROOT.glob(f"{number:02d}_*")
        subprocess.run(
            [sys.executable, __file__, str(section)],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        check_section(Path(sys.argv[1]).resolve())

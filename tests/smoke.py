"""モデルやデータを取得せずに各セクションのインポートと基本設定を検査する。"""

import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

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


def check_training(number: int, section: Path) -> None:
    import config
    import torch

    suffix = "_lora" if number == 3 else ""
    training = importlib.import_module("train" + suffix)
    evaluation = importlib.import_module("evaluate" + suffix)
    args = training.build_training_args()
    evaluation_args = evaluation.build_eval_args()

    assert Path(config.LOG_DIR) == section / "logs"
    assert args.warmup_steps == config.WARMUP_RATIO
    assert args.learning_rate == config.LEARNING_RATE
    assert args.per_device_eval_batch_size == config.BATCH_SIZE
    assert args.remove_unused_columns == (number < 4)
    batch_size = config.EVAL_BATCH_SIZE if number == 5 else config.BATCH_SIZE
    assert evaluation_args.per_device_eval_batch_size == batch_size
    assert evaluation_args.eval_accumulation_steps == {5: 20, 6: 1}.get(number)
    assert evaluation_args.remove_unused_columns == (number < 5)
    for options in (args, evaluation_args):
        assert Path(options.output_dir) == section / "checkpoints"
        assert options.fp16 == (number != 6 and torch.cuda.is_available())
        assert options.dataloader_pin_memory == torch.cuda.is_available()


def check_diffusion(number: int) -> None:
    import load_pipeline
    import torch

    with (
        patch.object(load_pipeline, "get_device", return_value="cuda:1"),
        patch.object(load_pipeline, "load_sd_pipeline") as load,
    ):
        if number == 7:
            load_pipeline.load_text_to_image_pipeline()
            assert load.call_args.args[2:] == ("cuda:1", torch.float16)
        else:
            load_pipeline.load_base_pipeline()
            assert load.call_args.args[2:] == ("cuda:1", torch.float32)
            components = load_pipeline.prepare_train_components()
            assert load.call_args.args[2:] == ("cuda:1", torch.float32)
            assert components["torch_dtype"] == torch.float32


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
        check_training(number, section)
    elif number in (7, 8):
        check_diffusion(number)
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
    elif number == 14:
        import config
        import inference_api

        assert config.PROJECT_ROOT == section
        assert inference_api.health() == {"status": "ok", "model_loaded": False}

    print(f"OK  {section.name} ({len(scripts)} files)")


def main() -> None:
    # 章ごとに異なる config や dataset が混ざらないようにする。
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

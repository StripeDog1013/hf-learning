import shutil
from pathlib import Path

import torch

from config import (
    BEST_MODEL_DIR,
    CHECKPOINT_DIR,
    LATEST_MODEL_DIR,
    MODEL_DIR,
)
from utils import (
    get_timestamp,
    print_header,
    save_json,
)


def ensure_directory(
    directory: Path,
):
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# ============================================================
# PyTorch Checkpoint
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch: int,
    loss: float,
    save_dir: Path,
):
    ensure_directory(save_dir)

    checkpoint_path = (
        save_dir
        / f"checkpoint_epoch_{epoch}.pt"
    )

    torch.save(
        {
            "epoch": epoch,
            "loss": loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": (
                optimizer.state_dict()
                if optimizer is not None
                else None
            ),
        },
        checkpoint_path,
    )

    return checkpoint_path


def load_checkpoint(
    model,
    optimizer,
    checkpoint_path: Path,
    device,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    if (
        optimizer is not None
        and checkpoint["optimizer_state_dict"] is not None
    ):
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    return (
        checkpoint["epoch"],
        checkpoint["loss"],
    )


def save_pytorch_model(
    model,
    save_dir: Path,
    metadata: dict | None = None,
):
    ensure_directory(save_dir)

    model_path = save_dir / "model.pt"

    torch.save(
        model.state_dict(),
        model_path,
    )

    save_json(
        {
            "format": "pytorch_state_dict",
            "model_path": str(model_path),
            "timestamp": get_timestamp(),
            "metadata": metadata or {},
        },
        save_dir / "metadata.json",
    )

    return model_path


def load_pytorch_model(
    model,
    model_path: Path,
    device,
):
    state_dict = torch.load(
        model_path,
        map_location=device,
    )

    model.load_state_dict(
        state_dict
    )

    model.to(device)
    model.eval()

    return model


# ============================================================
# Hugging Face save_pretrained / from_pretrained
# ============================================================

def save_pretrained_model(
    model,
    save_dir: Path,
    tokenizer=None,
    processor=None,
    metadata: dict | None = None,
):
    ensure_directory(save_dir)

    model.save_pretrained(
        save_dir,
        safe_serialization=True,
    )

    if tokenizer is not None:
        tokenizer.save_pretrained(
            save_dir
        )

    if processor is not None:
        processor.save_pretrained(
            save_dir
        )

    save_json(
        {
            "format": "huggingface_pretrained",
            "save_dir": str(save_dir),
            "has_tokenizer": tokenizer is not None,
            "has_processor": processor is not None,
            "timestamp": get_timestamp(),
            "metadata": metadata or {},
        },
        save_dir / "metadata.json",
    )

    return save_dir


def load_pretrained_model(
    model_class,
    model_dir: Path,
    device=None,
    torch_dtype=None,
    **kwargs,
):
    model = model_class.from_pretrained(
        model_dir,
        torch_dtype=torch_dtype,
        **kwargs,
    )

    if device is not None:
        model.to(device)

    model.eval()

    return model


def load_pretrained_tokenizer(
    tokenizer_class,
    model_dir: Path,
    **kwargs,
):
    return tokenizer_class.from_pretrained(
        model_dir,
        **kwargs,
    )


def load_pretrained_processor(
    processor_class,
    model_dir: Path,
    **kwargs,
):
    return processor_class.from_pretrained(
        model_dir,
        **kwargs,
    )


# ============================================================
# Best / Latest / Version Management
# ============================================================

def save_best_pytorch_model(
    model,
    loss: float,
):
    return save_pytorch_model(
        model=model,
        save_dir=BEST_MODEL_DIR,
        metadata={
            "loss": loss,
            "type": "best",
        },
    )


def save_latest_pytorch_model(
    model,
):
    return save_pytorch_model(
        model=model,
        save_dir=LATEST_MODEL_DIR,
        metadata={
            "type": "latest",
        },
    )


def save_best_pretrained_model(
    model,
    tokenizer=None,
    processor=None,
    score: float | None = None,
):
    return save_pretrained_model(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        save_dir=BEST_MODEL_DIR,
        metadata={
            "score": score,
            "type": "best",
        },
    )


def save_latest_pretrained_model(
    model,
    tokenizer=None,
    processor=None,
):
    return save_pretrained_model(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        save_dir=LATEST_MODEL_DIR,
        metadata={
            "type": "latest",
        },
    )


def save_version_pytorch_model(
    model,
    version_name: str,
    metadata: dict | None = None,
):
    version_dir = MODEL_DIR / version_name

    return save_pytorch_model(
        model=model,
        save_dir=version_dir,
        metadata={
            "version": version_name,
            **(metadata or {}),
        },
    )


def save_version_pretrained_model(
    model,
    version_name: str,
    tokenizer=None,
    processor=None,
    metadata: dict | None = None,
):
    version_dir = MODEL_DIR / version_name

    return save_pretrained_model(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
        save_dir=version_dir,
        metadata={
            "version": version_name,
            **(metadata or {}),
        },
    )


# ============================================================
# Utilities
# ============================================================

def list_saved_models():
    print_header("Saved Models")

    if not MODEL_DIR.exists():
        return []

    directories = sorted(
        [
            path
            for path in MODEL_DIR.iterdir()
            if path.is_dir()
        ]
    )

    for directory in directories:
        metadata_path = (
            directory
            / "metadata.json"
        )

        if metadata_path.exists():
            print(
                f"- {directory.name} "
                f"(metadata: yes)"
            )
        else:
            print(
                f"- {directory.name}"
            )

    return directories


def remove_model(
    model_dir: Path,
):
    if model_dir.exists():
        shutil.rmtree(model_dir)


def copy_model_version(
    src_dir: Path,
    version_name: str,
):
    dst_dir = MODEL_DIR / version_name

    if dst_dir.exists():
        shutil.rmtree(dst_dir)

    shutil.copytree(
        src_dir,
        dst_dir,
    )

    return dst_dir


def print_model_summary():
    print_header("Model Manager")

    print(f"MODEL_DIR       : {MODEL_DIR}")
    print(f"CHECKPOINT_DIR  : {CHECKPOINT_DIR}")
    print(f"BEST_MODEL_DIR  : {BEST_MODEL_DIR}")
    print(f"LATEST_MODEL_DIR: {LATEST_MODEL_DIR}")


def main():
    print_model_summary()
    list_saved_models()


if __name__ == "__main__":
    main()
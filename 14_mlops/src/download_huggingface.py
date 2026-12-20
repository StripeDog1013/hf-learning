from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import (
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
)

from config import (
    HF_REPO_ID,
    MODEL_DIR,
)
from hf_learning.utils import print_header


# ============================================================
# Settings
# ============================================================

DOWNLOAD_DIR = MODEL_DIR / "downloaded_model"

LOAD_TOKENIZER = True
LOAD_PROCESSOR = False

# ============================================================


def download_repository():

    print_header("Download Repository")

    local_dir = snapshot_download(
        repo_id=HF_REPO_ID,
        repo_type="model",
        local_dir=DOWNLOAD_DIR,
        local_dir_use_symlinks=False,
    )

    print(f"Downloaded to: {local_dir}")

    return Path(local_dir)


def load_assets(model_dir: Path):

    print_header("Load Model")

    model = AutoModel.from_pretrained(
        model_dir,
    )

    tokenizer = None
    processor = None

    if LOAD_TOKENIZER:

        tokenizer = AutoTokenizer.from_pretrained(
            model_dir,
        )

    if LOAD_PROCESSOR:

        processor = AutoProcessor.from_pretrained(
            model_dir,
        )

    print("Model loaded successfully.")

    return (
        model,
        tokenizer,
        processor,
    )


def print_summary(
    model,
    tokenizer,
    processor,
):

    print_header("Summary")

    print(
        f"Model      : {type(model).__name__}"
    )

    print(
        f"Tokenizer  : {'Loaded' if tokenizer else 'None'}"
    )

    print(
        f"Processor  : {'Loaded' if processor else 'None'}"
    )


def main():

    print_header(
        "Download Hugging Face"
    )

    model_dir = download_repository()

    model, tokenizer, processor = load_assets(
        model_dir
    )

    print_summary(
        model,
        tokenizer,
        processor,
    )


if __name__ == "__main__":
    main()
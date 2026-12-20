import os
from pathlib import Path

from huggingface_hub import create_repo, login
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
)

from config import (
    HF_REPO_ID,
    LLM_MODEL_NAME,
    MODEL_DIR,
)
from hf_learning.utils import print_header


PRIVATE_REPOSITORY = False

LOCAL_SAVE_DIR = MODEL_DIR / "hub_upload_model"

UPLOAD_TOKENIZER = True
UPLOAD_PROCESSOR = False


def login_huggingface():
    token = os.getenv("HF_TOKEN")

    if token:
        login(token=token)
    else:
        print("Using cached Hugging Face login.")


def load_model_and_assets():
    print_header("Load Model")

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
    )

    tokenizer = None
    processor = None

    if UPLOAD_TOKENIZER:
        tokenizer = AutoTokenizer.from_pretrained(
            LLM_MODEL_NAME,
        )

    if UPLOAD_PROCESSOR:
        processor = AutoProcessor.from_pretrained(
            LLM_MODEL_NAME,
        )

    return model, tokenizer, processor


def save_pretrained_local(
    model,
    tokenizer=None,
    processor=None,
    save_dir: Path = LOCAL_SAVE_DIR,
):
    print_header("Save Local")

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save_pretrained(
        save_dir,
        safe_serialization=True,
    )

    if tokenizer is not None:
        tokenizer.save_pretrained(
            save_dir,
        )

    if processor is not None:
        processor.save_pretrained(
            save_dir,
        )

    print(f"Saved: {save_dir}")

    return save_dir


def push_pretrained_to_hub(
    save_dir: Path,
    repo_id: str,
    private: bool,
):
    print_header("Create Repository")

    create_repo(
        repo_id=repo_id,
        private=private,
        exist_ok=True,
    )

    print_header("Push to Hub")

    # save_pretrained済みフォルダを丸ごとpush
    from huggingface_hub import upload_folder

    upload_folder(
        folder_path=str(save_dir),
        repo_id=repo_id,
        repo_type="model",
    )

    print("Upload completed.")


def main():
    print_header("Upload Hugging Face")

    login_huggingface()

    model, tokenizer, processor = load_model_and_assets()

    save_dir = save_pretrained_local(
        model=model,
        tokenizer=tokenizer,
        processor=processor,
    )

    push_pretrained_to_hub(
        save_dir=save_dir,
        repo_id=HF_REPO_ID,
        private=PRIVATE_REPOSITORY,
    )

    print_header("Finished")
    print(f"https://huggingface.co/{HF_REPO_ID}")


if __name__ == "__main__":
    main()
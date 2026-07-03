import os
import subprocess
from pathlib import Path

from config import (
    CUDA_ID,
    FLUX_BASE_MODEL_NAME,
    FLUX_LORA_DIR,
    GRADIENT_ACCUMULATION_STEPS,
    TRAIN_HEIGHT,
    IMAGE_DIR,
    LEARNING_RATE,
    NUM_EPOCHS,
    PHYSICAL_CUDA_ID,
    SEED,
    TRAIN_BATCH_SIZE,
    USE_CUDA_VISIBLE_DEVICES,
    create_dirs,
)
from utils import print_header, save_training_log


if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(
        PHYSICAL_CUDA_ID
    )

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# 公式Diffusersスクリプトを配置する想定
# https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux.py
TRAIN_SCRIPT_PATH = (
    Path(__file__).resolve().parent
    / "train_dreambooth_lora_flux.py"
)

# 学習対象を表すトリガー文
# 例: "a photo of sks dog"
INSTANCE_PROMPT = (
    "a daifuku_cat wearing a wizard hat, blue eyes, cream white fur, gray tabby markings on face, striped tail, realistic, highly detailed, soft lighting,"
)

MIXED_PRECISION = "bf16"
RESOLUTION = TRAIN_HEIGHT
MAX_TRAIN_STEPS = None


def check_files():

    if not TRAIN_SCRIPT_PATH.exists():
        raise FileNotFoundError(
            f"Training script not found:\n"
            f"{TRAIN_SCRIPT_PATH}\n\n"
            "Please download train_dreambooth_lora_flux.py "
            "from the Diffusers examples/dreambooth directory "
            "and place it in this src folder."
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    image_files = [
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower()
        in [".jpg", ".jpeg", ".JPG", ".png", ".webp"]
    ]

    if len(image_files) == 0:
        raise RuntimeError(
            f"No training images found in {IMAGE_DIR}"
        )


def build_command():

    command = [
        "accelerate",
        "launch",
        str(TRAIN_SCRIPT_PATH),

        "--pretrained_model_name_or_path",
        FLUX_BASE_MODEL_NAME,

        "--instance_data_dir",
        str(IMAGE_DIR),

        "--instance_prompt",
        INSTANCE_PROMPT,

        "--output_dir",
        str(FLUX_LORA_DIR),

        "--resolution",
        str(RESOLUTION),

        "--train_batch_size",
        str(TRAIN_BATCH_SIZE),

        "--gradient_accumulation_steps",
        str(GRADIENT_ACCUMULATION_STEPS),

        "--learning_rate",
        str(LEARNING_RATE),

        "--num_train_epochs",
        str(NUM_EPOCHS),

        "--mixed_precision",
        MIXED_PRECISION,

        "--seed",
        str(SEED),

        "--rank",
        "16",
    ]

    if MAX_TRAIN_STEPS is not None:
        command.extend(
            [
                "--max_train_steps",
                str(MAX_TRAIN_STEPS),
            ]
        )

    return command


def main():

    print_header("Train FLUX LoRA")

    create_dirs()
    check_files()

    print_header("Settings")
    print(f"Base model      : {FLUX_BASE_MODEL_NAME}")
    print(f"Image dir       : {IMAGE_DIR}")
    print(f"Output dir      : {FLUX_LORA_DIR}")
    print(f"Instance prompt : {INSTANCE_PROMPT}")
    print(f"Resolution      : {RESOLUTION}")
    print(f"CUDA_ID         : {CUDA_ID}")
    print(f"PHYSICAL_CUDA_ID: {PHYSICAL_CUDA_ID}")

    command = build_command()

    print_header("Command")
    print(" ".join(command))

    result = subprocess.run(
        command,
        check=False,
    )

    log_path = save_training_log(
        {
            "script": "train_flux_lora.py",
            "base_model": FLUX_BASE_MODEL_NAME,
            "train_script": str(TRAIN_SCRIPT_PATH),
            "image_dir": str(IMAGE_DIR),
            "output_dir": str(FLUX_LORA_DIR),
            "instance_prompt": INSTANCE_PROMPT,
            "resolution": RESOLUTION,
            "batch_size": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": (
                GRADIENT_ACCUMULATION_STEPS
            ),
            "learning_rate": LEARNING_RATE,
            "num_epochs": NUM_EPOCHS,
            "mixed_precision": MIXED_PRECISION,
            "return_code": result.returncode,
        },
        FLUX_LORA_DIR,
    )

    print_header("Finished")
    print(f"Return code: {result.returncode}")
    print(f"Log: {log_path}")

    if result.returncode != 0:
        raise RuntimeError(
            "FLUX LoRA training failed."
        )


if __name__ == "__main__":
    main()
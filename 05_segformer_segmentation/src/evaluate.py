from config import (
    CUDA_ID,
    EVAL_BATCH_SIZE,
    OUTPUT_DIR,
    SEED,
)

import torch
from transformers import Trainer, TrainingArguments

from device import print_device_info
from dataset import load_datasets
from image_processor import load_image_processor, transform_dataset
from load_model import load_model_for_inference

MODEL_PATH = f"{OUTPUT_DIR}/final_model"


def build_eval_args():
    return TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        fp16=torch.cuda.is_available(),
        dataloader_pin_memory=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
        remove_unused_columns=False,
        eval_accumulation_steps=20,
    )


def main():
    print_device_info(cuda_id=CUDA_ID)

    _, valid_dataset = load_datasets()

    image_processor = load_image_processor(MODEL_PATH)

    valid_dataset = transform_dataset(
        valid_dataset,
        image_processor,
    )

    model = load_model_for_inference(
        MODEL_PATH,
        cuda_id=CUDA_ID,
    )

    trainer = Trainer(
        model=model,
        args=build_eval_args(),
        eval_dataset=valid_dataset,
    )

    metrics = trainer.evaluate()

    print("\n=== Evaluation Result ===")
    print(metrics)


if __name__ == "__main__":
    main()

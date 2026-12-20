from typing import Literal

from config import (
    CUDA_ID,
    MODEL_NAME,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_RATIO,
    LOGGING_STEPS,
    SAVE_STEPS,
    EVAL_STEPS,
    OUTPUT_DIR,
    SAVE_TOTAL_LIMIT,
    LOAD_BEST_MODEL_AT_END,
    EVALUATION_STRATEGY,
    SAVE_STRATEGY,
    SEED,
)

import torch
from transformers import TrainingArguments

from hf_learning.vision import VisionTrainer

from device import print_device_info
from dataset import (
    load_datasets,
    print_dataset_info,
)

from image_processor import (
    load_image_processor,
    transform_dataset,
    collate_fn,
)

from load_model import load_model, load_model_for_inference
from utils import (
    initialize_seed,
    print_model_info,
)


def build_training_args():
    return TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_RATIO,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        eval_strategy=EVALUATION_STRATEGY,
        save_strategy=SAVE_STRATEGY,
        load_best_model_at_end=LOAD_BEST_MODEL_AT_END,
        fp16=False,  # DETR は再開・追加学習でも単精度を使う
        dataloader_pin_memory=torch.cuda.is_available(),
        report_to="none",
        seed=SEED,
        remove_unused_columns=False,
    )


def main(*, mode: Literal["train", "resume", "continue"] = "train") -> None:
    initialize_seed(SEED)

    print_device_info(
        cuda_id=CUDA_ID,
    )

    train_dataset, valid_dataset = (
        load_datasets()
    )

    print_dataset_info(
        train_dataset,
        "Train Dataset",
    )

    print_dataset_info(
        valid_dataset,
        "Validation Dataset",
    )

    base_model = f"{OUTPUT_DIR}/final_model" if mode == "continue" else MODEL_NAME
    image_processor = load_image_processor(base_model)

    train_dataset = transform_dataset(
        train_dataset,
        image_processor,
    )

    valid_dataset = transform_dataset(
        valid_dataset,
        image_processor,
    )

    if mode == "continue":
        model = load_model_for_inference(base_model, cuda_id=CUDA_ID)
    else:
        model = load_model(cuda_id=CUDA_ID)

    print_model_info(model)

    print(
        "Model Device:",
        next(model.parameters()).device,
    )

    training_args = build_training_args()

    trainer = VisionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collate_fn,
    )

    trainer.train(resume_from_checkpoint=mode == "resume")

    model_name = "continued_model" if mode == "continue" else "final_model"
    final_model_dir = f"{OUTPUT_DIR}/{model_name}"

    trainer.save_model(final_model_dir)
    image_processor.save_pretrained(
        final_model_dir,
    )

    print("\nTraining completed.")
    print(f"Model saved to: {final_model_dir}")


if __name__ == "__main__":
    main()

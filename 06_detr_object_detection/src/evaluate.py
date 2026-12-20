import config

from transformers import Trainer

from hf_learning import training
from hf_learning.device import print_device_info
from dataset import load_datasets, print_dataset_info
from image_processor import (
    load_image_processor,
    transform_dataset,
    collate_fn,
)
from load_model import load_model_for_inference

MODEL_PATH = f"{config.OUTPUT_DIR}/final_model"


def build_eval_args():
    return training.build_eval_args(
        config,
        fp16_on_cuda=False,
        remove_unused_columns=False,
        eval_accumulation_steps=1,
    )


def main():
    print_device_info(cuda_id=config.CUDA_ID)

    _, valid_dataset = load_datasets()

    print_dataset_info(
        valid_dataset,
        "Validation Dataset",
    )

    image_processor = load_image_processor(MODEL_PATH)

    valid_dataset = transform_dataset(
        valid_dataset,
        image_processor,
    )

    model = load_model_for_inference(
        MODEL_PATH,
        cuda_id=config.CUDA_ID,
    )

    trainer = Trainer(
        model=model,
        args=build_eval_args(),
        eval_dataset=valid_dataset,
        data_collator=collate_fn,
    )

    metrics = trainer.evaluate()

    print("\n=== Evaluation Result ===")
    print(metrics)

    if "eval_loss" in metrics:
        print(f"\nEval Loss: {metrics['eval_loss']:.4f}")


if __name__ == "__main__":
    main()

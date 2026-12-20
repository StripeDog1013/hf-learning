import config

from transformers import Trainer

from hf_learning import training
from hf_learning.device import print_device_info
from dataset import load_datasets
from image_processor import load_image_processor, transform_dataset
from load_model import load_model_for_inference

MODEL_PATH = f"{config.OUTPUT_DIR}/final_model"


def build_eval_args():
    return training.build_eval_args(
        config,
        batch_size=config.EVAL_BATCH_SIZE,
        remove_unused_columns=False,
        eval_accumulation_steps=20,
    )


def main():
    print_device_info(cuda_id=config.CUDA_ID)

    _, valid_dataset = load_datasets()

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
    )

    metrics = trainer.evaluate()

    print("\n=== Evaluation Result ===")
    print(metrics)


if __name__ == "__main__":
    main()

import config

from transformers import set_seed

from hf_learning import training
from hf_learning.device import print_device_info
from hf_learning.vision import TrainMode, VisionTrainer, train_and_save
from dataset import load_datasets, print_dataset_info
from image_processor import collate_fn, load_image_processor, transform_dataset
from load_model import load_model, load_model_for_inference


def build_training_args():
    # DETR は再開・追加学習でも単精度を使う。
    return training.build_training_args(
        config, fp16_on_cuda=False, remove_unused_columns=False
    )


def main(*, mode: TrainMode = "train") -> None:
    set_seed(config.SEED)
    print_device_info(config.CUDA_ID)
    train_dataset, valid_dataset = load_datasets()
    print_dataset_info(train_dataset, "Train Dataset")
    print_dataset_info(valid_dataset, "Validation Dataset")

    base_model = (
        f"{config.OUTPUT_DIR}/final_model" if mode == "continue" else config.MODEL_NAME
    )
    image_processor = load_image_processor(base_model)
    train_dataset = transform_dataset(train_dataset, image_processor)
    valid_dataset = transform_dataset(valid_dataset, image_processor)

    if mode == "continue":
        model = load_model_for_inference(base_model, cuda_id=config.CUDA_ID)
    else:
        model = load_model(cuda_id=config.CUDA_ID)
    training.print_model_info(model)
    print("Model Device:", next(model.parameters()).device)

    trainer = VisionTrainer(
        model=model,
        args=build_training_args(),
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collate_fn,
    )
    train_and_save(trainer, image_processor, mode)


if __name__ == "__main__":
    main()

"""Trainer の設定と学習前に確認するデータ・モデルの情報。"""

import torch
from transformers import TrainingArguments


def _common_args(config, fp16_on_cuda: bool) -> dict:
    cuda = torch.cuda.is_available()
    return {
        "output_dir": config.OUTPUT_DIR,
        "fp16": cuda and fp16_on_cuda,
        "dataloader_pin_memory": cuda,
        "report_to": "none",
        "seed": config.SEED,
    }


def build_training_args(
    config, *, fp16_on_cuda: bool = True, remove_unused_columns: bool = True
) -> TrainingArguments:
    return TrainingArguments(
        **_common_args(config, fp16_on_cuda),
        num_train_epochs=config.NUM_EPOCHS,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        warmup_steps=config.WARMUP_RATIO,
        logging_steps=config.LOGGING_STEPS,
        save_steps=config.SAVE_STEPS,
        eval_steps=config.EVAL_STEPS,
        save_total_limit=config.SAVE_TOTAL_LIMIT,
        eval_strategy=config.EVALUATION_STRATEGY,
        save_strategy=config.SAVE_STRATEGY,
        load_best_model_at_end=config.LOAD_BEST_MODEL_AT_END,
        remove_unused_columns=remove_unused_columns,
    )


def build_eval_args(
    config,
    *,
    batch_size: int | None = None,
    fp16_on_cuda: bool = True,
    remove_unused_columns: bool = True,
    eval_accumulation_steps: int | None = None,
) -> TrainingArguments:
    if batch_size is None:
        batch_size = config.BATCH_SIZE
    return TrainingArguments(
        **_common_args(config, fp16_on_cuda),
        per_device_eval_batch_size=batch_size,
        remove_unused_columns=remove_unused_columns,
        eval_accumulation_steps=eval_accumulation_steps,
    )


def print_dataset_info(dataset, title: str = "Dataset") -> None:
    print(f"\n=== {title} ===")
    print(f"Rows    : {len(dataset)}")
    print(f"Columns : {dataset.column_names}")
    if len(dataset):
        print("\nFirst Sample")
        print(dataset[0])


def count_trainable_parameters(model: torch.nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def print_model_info(model: torch.nn.Module) -> None:
    trainable, total = count_trainable_parameters(model)
    ratio = 100 * trainable / total if total else 0
    print("\n=== Model Information ===")
    print(f"Trainable Parameters : {trainable:,}")
    print(f"Total Parameters     : {total:,}")
    print(f"Trainable Ratio      : {ratio:.4f}%")

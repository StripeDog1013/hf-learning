import os

from config import (
    CUDA_ID,
    LOG_DIR,
    PHYSICAL_CUDA_ID,
    SEED,
    USE_CUDA_VISIBLE_DEVICES,
    create_dirs,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_CUDA_ID)

import torch
from tqdm import tqdm
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from hf_learning.device import get_torch_device, print_device_info, set_seed
from hf_learning.utils import get_timestamp, print_header, save_json


DATASET_NAME = "glue"
DATASET_CONFIG = "sst2"
SPLIT = "validation"

MAX_LENGTH = 128
BATCH_SIZE = 16

# 評価用なので分類モデルを使用
EVAL_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"


def load_eval_model(device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(
        EVAL_MODEL_NAME
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        EVAL_MODEL_NAME
    )

    model.to(device)
    model.eval()

    return tokenizer, model


def load_eval_dataset(tokenizer):
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=SPLIT,
    )

    def tokenize_fn(batch):
        return tokenizer(
            batch["sentence"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )

    dataset = dataset.map(
        tokenize_fn,
        batched=True,
    )

    dataset = dataset.rename_column(
        "label",
        "labels",
    )

    dataset.set_format(
        type="torch",
        columns=[
            "input_ids",
            "attention_mask",
            "labels",
        ],
    )

    return dataset


def evaluate(
    model,
    dataset,
    device: torch.device,
):
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    total_loss = 0.0
    total_correct = 0
    total_count = 0

    loss_fn = torch.nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for batch in tqdm(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            logits = outputs.logits

            loss = loss_fn(
                logits,
                labels,
            )

            preds = torch.argmax(
                logits,
                dim=-1,
            )

            total_loss += loss.item() * labels.size(0)
            total_correct += (preds == labels).sum().item()
            total_count += labels.size(0)

    avg_loss = total_loss / total_count
    accuracy = total_correct / total_count

    return {
        "loss": avg_loss,
        "accuracy": accuracy,
        "total_count": total_count,
    }


def main():
    print_header("Evaluate Model")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    print_header("Model")
    print(EVAL_MODEL_NAME)

    tokenizer, model = load_eval_model(
        device=device
    )

    dataset = load_eval_dataset(
        tokenizer=tokenizer
    )

    metrics = evaluate(
        model=model,
        dataset=dataset,
        device=device,
    )

    print_header("Metrics")
    print(f"Loss     : {metrics['loss']:.6f}")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Samples  : {metrics['total_count']}")

    log_path = (
        LOG_DIR
        / f"evaluate_model_{get_timestamp()}.json"
    )

    save_json(
        {
            "script": "evaluate_model.py",
            "model_name": EVAL_MODEL_NAME,
            "dataset": f"{DATASET_NAME}/{DATASET_CONFIG}",
            "split": SPLIT,
            "metrics": metrics,
        },
        log_path,
        indent=4,
    )

    print_header("Saved")
    print(log_path)


if __name__ == "__main__":
    main()
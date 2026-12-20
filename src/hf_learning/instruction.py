"""通常のファインチューニングと LoRA で共有する指示データの処理。"""

import math

from datasets import load_dataset
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

from .training import print_dataset_info


def load_json_dataset(file_path: str):
    return load_dataset("json", data_files=file_path, split="train")


def build_prompt(instruction: str) -> str:
    return f"### Instruction:\n{instruction}\n\n### Response:\n"


def tokenize_example(example: dict, tokenizer, max_length: int) -> dict:
    text = build_prompt(example["instruction"]) + str(example["response"])
    tokenized = tokenizer(
        text, max_length=max_length, truncation=True, padding="max_length"
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def tokenize_dataset(dataset, tokenizer, max_length: int):
    return dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
        remove_columns=dataset.column_names,
    )


def print_tokenized_sample(dataset, tokenizer, index: int = 0) -> None:
    sample = dataset[index]
    print("\n=== Tokenized Sample ===")
    print(f"input_ids length      : {len(sample['input_ids'])}")
    print(f"attention_mask length : {len(sample['attention_mask'])}")
    print(f"labels length         : {len(sample['labels'])}")
    print("\n=== Decoded Text ===")
    print(tokenizer.decode(sample["input_ids"], skip_special_tokens=False))


def build_trainer(
    model,
    tokenizer,
    args: TrainingArguments,
    *,
    valid_file: str,
    max_length: int,
    train_file: str | None = None,
) -> Trainer:
    """評価時は検証ファイルだけを読み込む。"""

    def prepare(file_path: str, title: str):
        dataset = load_json_dataset(file_path)
        print_dataset_info(dataset, title)
        return tokenize_dataset(dataset, tokenizer, max_length)

    train = prepare(train_file, "Train Dataset") if train_file is not None else None
    valid = prepare(valid_file, "Validation Dataset")
    print_tokenized_sample(train if train is not None else valid, tokenizer)
    return Trainer(
        model=model,
        args=args,
        train_dataset=train,
        eval_dataset=valid,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )


def print_eval_results(metrics: dict, title: str = "Evaluation Result") -> None:
    print(f"\n=== {title} ===")
    print(metrics)
    loss = metrics.get("eval_loss")
    if loss is not None:
        print(f"\nEval loss  : {loss:.4f}")
        print(f"Perplexity : {math.exp(loss):.4f}")

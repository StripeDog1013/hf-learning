# 02_llm_finetune_trainer

> [uv のセットアップ](../README.md)を済ませて、この章のディレクトリから実行してください。

## 概要

本章では Hugging Face Trainer を利用して LLM のファインチューニングを行う。

前章：

```txt
01_llm_inference
```

では推論のみを行った。

本章では、

```txt
事前学習済みLLM
↓
独自データ
↓
ファインチューニング
```

を学習する。

---

## 目的

以下を理解する。

* Dataset
* Tokenizer
* Trainer
* TrainingArguments
* Fine-Tuning
* Checkpoint
* Resume Training
* Evaluation

---

## ディレクトリ構成

```txt
02_llm_finetune_trainer/
├─ checkpoints/
├─ data/
├─ logs/
├─ README.md
└─ src/
    ├─ config.py
    ├─ device.py
    ├─ dataset.py
    ├─ tokenizer_utils.py
    ├─ load_model.py
    ├─ utils.py
    ├─ train.py
    ├─ resume_train.py
    ├─ evaluate.py
    └─ inference.py
```

---

## 使用モデル

例：

```python
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
```

学習時は比較的小型のモデルを利用する。

---

## 使用データセット

この章の `data/train.jsonl` と `data/valid.jsonl` を UTF-8 で用意します。
1 行に 1 件ずつ、質問を `instruction`、回答を `response` に入れます。検証用には学習とは別の例を使います。

`data/train.jsonl`

```json
{"instruction":"日本の首都はどこですか？","response":"東京です。"}
```

`data/valid.jsonl`

```json
{"instruction":"フランスの首都はどこですか？","response":"パリです。"}
```

---

## 学習の流れ

```txt
Dataset
↓
Tokenizer
↓
Token IDs
↓
Trainer
↓
Fine-Tuning
↓
Checkpoint
↓
Evaluation
```

---

## Dataset読込

```python
from datasets import load_dataset

from config import TRAIN_FILE

dataset = load_dataset("json", data_files=TRAIN_FILE, split="train")
```

---

## Tokenization

```python
tokenizer(
    text,
    truncation=True,
    padding="max_length",
    max_length=256,
)
```

出力：

```txt
input_ids
attention_mask
```

---

## Data Collator

役割：

```txt
複数サンプル
↓
バッチ化
```

例：

```python
DataCollatorForLanguageModeling
```

---

## Trainer

Trainerは学習ループを自動化する。

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)
```

---

## TrainingArguments

代表的な設定：

```python
TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=5,
    learning_rate=5e-5,
    per_device_train_batch_size=4,
)
```

---

### num_train_epochs

学習回数

例：

```python
num_train_epochs=5
```

---

### learning_rate

学習率

例：

```python
learning_rate=5e-5
```

---

### per_device_train_batch_size

バッチサイズ

例：

```python
per_device_train_batch_size=4
```

---

### save_steps

チェックポイント保存間隔

例：

```python
save_steps=100
```

---

## 学習実行

```powershell
uv run --locked python src/train.py
```

出力：

```txt
loss
learning_rate
epoch
```

---

## Checkpoint

保存先：

```txt
checkpoints/
├─ checkpoint-100
├─ checkpoint-200
└─ checkpoint-300
```

内容：

```txt
model
optimizer
scheduler
trainer_state
```

---

## Resume Training

`checkpoints/checkpoint-*` がある場合に、直近のチェックポイントから学習を再開します。

途中から再開する。

```powershell
uv run --locked python src/resume_train.py
```

内部：

```python
trainer.train(
    resume_from_checkpoint=True
)
```

---

## Evaluation

学習で保存した `checkpoints/final_model` を `data/valid.jsonl` で評価します。

```powershell
uv run --locked python src/evaluate.py
```

出力例：

```txt
eval_loss: 1.82
```

---

## Inference

学習済みモデルによる推論。

```powershell
uv run --locked python src/inference.py
```

入力：

```txt
Machine learning is
```

出力：

```txt
Machine learning is a field of artificial
intelligence that enables systems to learn
from data.
```

---

## 損失関数

LLMでは通常、

```txt
Cross Entropy Loss
```

が使用される。

目的：

```txt
正しい次トークン
↓
高確率
```

---

## 評価指標

### Loss

```txt
小さいほど良い
```

例：

```txt
5.0 → 2.0 → 1.0
```

---

### Perplexity

```txt
PPL = exp(loss)
```

例：

```txt
Loss=2.0
↓
PPL≈7.39
```

---

## 学習済みモデル保存

```python
trainer.save_model(
    "checkpoints/final_model"
)
```

Tokenizerも保存：

```python
tokenizer.save_pretrained(
    "checkpoints/final_model"
)
```

---

## 学んだこと

* Dataset
* Tokenizer
* Trainer
* TrainingArguments
* Checkpoint
* Resume Training
* Evaluation
* Fine-Tuning
* Language Modeling

---

## 前章との違い

01_llm_inference

```txt
推論のみ
```

02_llm_finetune_trainer

```txt
学習
↓
評価
↓
推論
```

---

## 次章

```txt
03_peft_lora
```

LoRA を利用した軽量ファインチューニングを学習する。

# 13. SDXL / FLUX LoRA

> [uv のセットアップ](../README.md)を済ませて、この章のディレクトリから実行してください。

## 概要

本セクションでは、Stable Diffusion XL (SDXL) および FLUX を用いた LoRA (Low-Rank Adaptation) の学習・推論手法を学びます。

学習内容

* SDXL Base による画像生成
* SDXL LoRA の学習
* 学習済み LoRA の推論
* LoRA のマージ
* マージ済みモデルによる推論
* 複数 Prompt の一括生成
* 生成結果の比較
* FLUX による画像生成
* （発展）FLUX LoRA 学習

---

# フォルダ構成

```text
13_sdxl_flux_lora
│
├── checkpoints/
│   ├── sdxl_lora/
│   └── flux_lora/
│
├── data/
│   ├── images/
│   ├── captions/
│   └── dataset/
│       ├── train.json
│       └── valid.json
│
├── models/
│   └── merged_sdxl_lora/
│
├── outputs/
│
├── src/
│   ├── config.py
│   ├── dataset_utils.py
│   ├── pipeline_utils.py
│   │
│   ├── sdxl_inference.py
│   ├── train_sdxl_lora.py
│   ├── inference_sdxl_lora.py
│   ├── merge_lora.py
│   ├── merged_lora_inference.py
│   │
│   ├── flux_inference.py
│   ├── train_flux_lora.py
│   ├── train_dreambooth_lora_flux.py
│   ├── inference_flux_lora.py
│   │
│   ├── compare_lora.py
│   └── batch_inference.py
│
└── README.md
```

デバイス判定などは [各章の共通コード](../README.md#共通コード) を使います。

---

# 使用モデル

## SDXL

* stabilityai/stable-diffusion-xl-base-1.0

## FLUX

* black-forest-labs/FLUX.1-dev

---

# 学習データ

`data/images/` に画像を入れます。SDXL 用に `data/captions/cat001.txt` のような画像と同じ名前のテキストを用意できます。省略すると `DEFAULT_CAPTION` を使います。

例

```text
data/images/
 ├── cat001.png
 ├── cat002.png
 ├── cat003.png
```

`data/dataset/train.json` の例

```json
[
  {
    "image": "images/cat001.png",
    "caption": "a cream-colored cat with blue eyes"
  }
]
```

---

# キャプション作成のポイント

キャプションには学習させたい特徴を記述します。

例

* 被写体
* 毛色
* 目の色
* 模様
* ポーズ
* 背景
* 画風
* ライティング

例

```text
a cream-colored cat with blue eyes sitting on a sofa
```

---

# 実行手順

## ① データセット作成

```bash
uv run --locked python src/dataset_utils.py
```

---

## ② SDXL Base 推論

```bash
uv run --locked python src/sdxl_inference.py
```

---

## ③ SDXL LoRA 学習

```bash
uv run --locked python src/train_sdxl_lora.py
```

---

## ④ LoRA 推論

```bash
uv run --locked python src/inference_sdxl_lora.py
```

---

## ⑤ LoRA マージ

```bash
uv run --locked python src/merge_lora.py
```

---

## ⑥ マージ済みモデル推論

```bash
uv run --locked python src/merged_lora_inference.py
```

---

## ⑦ FLUX 推論

```bash
uv run --locked python src/flux_inference.py
```

---

## ⑧ 比較画像作成

```bash
uv run --locked python src/compare_lora.py
```

---

## ⑨ バッチ推論

```bash
uv run --locked python src/batch_inference.py
```

---

# 主な設定

config.py

```python
TRAIN_HEIGHT
TRAIN_WIDTH
GEN_HEIGHT
GEN_WIDTH
LEARNING_RATE
TRAIN_BATCH_SIZE
NUM_EPOCHS
LORA_RANK
LORA_ALPHA
GUIDANCE_SCALE
NUM_INFERENCE_STEPS
```

---

# 学習時の注意

SDXL は float32 で学習します。`GRADIENT_ACCUMULATION_STEPS` バッチごとに重みを更新し、最後の端数も学習に使います。`SAVE_STEPS` は更新回数で指定します。

## NaN が発生する場合

以下を推奨します。

* fp32 学習
* Learning Rate を下げる
* Gradient Clipping を使用する

例

```python
LEARNING_RATE = 5e-5
MAX_GRAD_NORM = 1.0
```

---

## GPU

本プロジェクトで検証した結果

| GPU                 | 結果               |
| ------------------- | ---------------- |
| RTX 4070 Ti (12GB)  | VRAM不足により学習速度が低下 |
| RTX 4000 Ada (20GB) | 安定して高速に学習可能      |

RTX 4000 Ada を学習用 GPU として使用することを推奨します。

---

# FLUX について

## 推論

FLUX 推論は利用可能です。

利用前に以下が必要です。

* Hugging Face アカウント
* FLUX.1-dev 利用規約への同意
* Hugging Face Token
* Public Gated Repository の Read 権限

---

## FLUX LoRA 学習

`uv.lock` の Diffusers 0.39 系と同梱の学習スクリプトを使用します。学習画像は `data/images/`、共通のプロンプトは `src/train_flux_lora.py` の `INSTANCE_PROMPT` で指定します。モデルの取得には上記のアクセス権が必要です。

```sh
uv run --locked hf auth login
uv run --locked python src/train_flux_lora.py
uv run --locked python src/inference_flux_lora.py
```

BF16 対応の CUDA 環境で混合精度を使い、それ以外では無効にします。FLUX の学習には大きなメモリが必要です。

---

# リファクタリング

本セクションでは以下を共通化しました。

* Pipeline 読み込み
* LoRA 読み込み
* xFormers 有効化
* Device 移動

共通処理は

```text
pipeline_utils.py
```

へまとめています。

---

# 学習内容

このセクションを通して以下を学習できます。

* LoRA の仕組み
* SDXL LoRA 学習
* LoRA 推論
* LoRA マージ
* マージモデルの利用
* バッチ生成
* SDXL と FLUX の違い
* FLUX の利用方法
* Hugging Face Gated Model の取り扱い

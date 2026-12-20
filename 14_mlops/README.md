# 14. MLOps

## 概要

本セクションでは、これまで学習してきたモデルを**実際に運用・配布・デプロイするための技術（MLOps）**を学びます。

これまでの章では、

* モデルの学習
* 推論
* LoRA
* Vision Language Model
* Diffusers

などを扱いました。

本章では、そのモデルを

* 保存
* 評価
* 高速化
* API化
* Hugging Face Hubへ公開
* Docker化

するまでの一連の流れを学びます。

---

# 学習内容

* モデル管理
* モデル評価
* 推論ベンチマーク
* ONNXへの変換
* ONNX Runtime推論
* FastAPIによる推論API
* Hugging Face Hubへの公開
* Hugging Face Hubからの取得
* Dockerによるデプロイ

---

# フォルダ構成

```text
14_mlops
│
├── checkpoints/
│
├── logs/
│
├── models/
│
├── outputs/
│
├── src/
│   ├── config.py
│   │
│   ├── model_manager.py
│   ├── evaluate_model.py
│   ├── benchmark.py
│   ├── export_onnx.py
│   ├── inference_onnx.py
│   │
│   ├── inference_api.py
│   ├── api_client.py
│   │
│   ├── upload_huggingface.py
│   ├── download_huggingface.py
│   │
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── docker-compose.gpu.yml
│
├── requirements.txt
└── README.md
```

---

# 各ファイルの役割

| ファイル                    | 内容                      |
| ----------------------- | ----------------------- |
| config.py               | 共通設定                    |
| [hf_learning](../src/hf_learning/) | デバイス選択、テキスト生成、ログ保存 |
| model_manager.py        | モデル保存・読み込み・バージョン管理      |
| evaluate_model.py       | モデル評価                   |
| benchmark.py            | CPU / CUDA / MPS ベンチマーク |
| export_onnx.py          | ONNX形式へ変換               |
| inference_onnx.py       | ONNX Runtime推論          |
| inference_api.py        | FastAPIによる推論API         |
| api_client.py           | APIクライアント               |
| upload_huggingface.py   | Hugging Face Hubへ公開     |
| download_huggingface.py | Hubからダウンロード             |
| Dockerfile              | Dockerイメージ作成            |
| docker-compose.yml      | CPU版コンテナ起動              |
| docker-compose.gpu.yml  | GPU版コンテナ起動              |

---

# 実行順

以下は `14_mlops/src/` で実行します。ローカルでは `uv run --locked --extra mlops` で [共通パッケージ](../src/hf_learning/) と追加依存を読み込みます。

## ① モデル管理

```bash
uv run --locked --extra mlops python model_manager.py
```

---

## ② モデル評価

```bash
uv run --locked --extra mlops python evaluate_model.py
```

---

## ③ ベンチマーク

```bash
uv run --locked --extra mlops python benchmark.py
```

---

## ④ ONNX変換

```bash
uv run --locked --extra mlops python export_onnx.py
```

---

## ⑤ ONNX Runtime推論

```bash
uv run --locked --extra mlops python inference_onnx.py
```

---

## ⑥ FastAPIサーバ起動

```bash
uv run --locked --extra mlops uvicorn inference_api:app --reload
```

---

## ⑦ APIクライアント

別ターミナル

```bash
uv run --locked --extra mlops python api_client.py
```

---

## ⑧ Hugging Face Hubへ公開

事前に

```bash
uv run --locked --extra mlops hf auth login
```

を実施します。

実行

```bash
uv run --locked --extra mlops python upload_huggingface.py
```

---

## ⑨ Hubからダウンロード

```bash
uv run --locked --extra mlops python download_huggingface.py
```

---

## ⑩ Docker

CPU版

```bash
docker compose up --build
```

GPU版

```bash
docker compose -f docker-compose.gpu.yml up --build
```

---

# FastAPI

起動後

Swagger UI

```text
http://127.0.0.1:8000/docs
```

Health Check

```text
http://127.0.0.1:8000/health
```

---

# Docker

## Dockerfile

Compose はリポジトリのルートをビルド対象にし、共通の `pyproject.toml`、`uv.lock` と `src/hf_learning/` を使います。CPU 版は `cpu`、GPU 版は `cu126` グループを選択します。

* Python環境構築
* ライブラリインストール
* ソースコード配置
* API起動

を定義しています。

---

## docker-compose.yml

Dockerコンテナの起動設定です。

主な設定

* ポート番号
* ボリューム共有
* 環境変数
* コンテナ名

---

## Volume

```yaml
volumes:
  - ../models:/app/models
  - ../outputs:/app/outputs
  - ../logs:/app/logs
```

ローカルとコンテナで共有されます。

一方、

```yaml
huggingface_cache:/root/.cache/huggingface
```

は Docker Volume であり、Dockerが管理する専用キャッシュ領域です。

---

# Hugging Face Hub

公開

```python
model.save_pretrained()

↓

upload_huggingface.py

↓

Hub

↓

download_huggingface.py

↓

from_pretrained()
```

これまで学習してきた

* LLM
* ViT
* SegFormer
* DETR
* VLM

などすべて同じ流れで公開できます。

---

# ONNX

本章では

DistilBERT

を使用してONNX化しています。

LLM（Qwen）は

* Dynamic Cache
* KV Cache
* Decoder Export

など追加知識が必要になるため、本章では対象外としています。

---

# リファクタリング

本章では以下の改善を行いました。

* `save_pretrained()` / `from_pretrained()` 対応
* `model_manager.py` の共通化
* FastAPI `lifespan` によるモデル管理
* APIの入力バリデーション追加
* エラーハンドリング追加
* Docker GPU対応
* Docker Volumeによるキャッシュ管理
* モデル・Tokenizer・Processorの共通アップロード

---

# この章で身につくこと

* モデル管理
* モデル評価
* 推論速度測定
* ONNX変換
* FastAPI
* REST API
* Hugging Face Hub
* Docker
* MLOpsの基本ワークフロー

---

# HF学習シリーズ完了

本章をもって、HF学習シリーズは完了です。

シリーズを通して、

* 環境構築
* PyTorch
* LLM
* LoRA
* ViT
* SegFormer
* DETR
* Diffusers
* VLM
* ControlNet
* SDXL / FLUX
* MLOps

まで一通り学習しました。

今後は、本シリーズで身につけた知識を基盤として、**3次元点群 × LLM** へ発展させていきます。

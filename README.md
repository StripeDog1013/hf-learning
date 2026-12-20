# hf-learning

Hugging Face のモデルを使って、テキスト生成、画像認識、画像生成、検索、追加学習を試すサンプル集です。00〜13 はリポジトリ直下の `pyproject.toml` と `uv.lock` を共有します。

## セットアップ

[uv](https://docs.astral.sh/uv/getting-started/installation/) をインストールし、リポジトリのルートで実行してください。動作確認には uv 0.14.0 と Python 3.12 を使いました。

```sh
uv sync --locked
uv run --locked python 00_env_check/src/env_check.py
```

uv が `.python-version` に従って Python 3.12 を用意し、`.venv` に依存パッケージをインストールします。Conda 環境の作成や仮想環境の手動有効化は不要です。

`CPU tensor OK` が表示され、コマンドが正常終了すれば準備完了です。Apple Silicon で MPS が利用できる場合は `MPS tensor OK` も表示されます。この確認では学習済みモデルを取得しません。

### NVIDIA GPU を使う場合

Linux と Windows では既定で CPU 版の PyTorch を使います。CUDA 12.6 対応の環境では、インストール時と実行時の両方で `cu126` を指定します。

```sh
uv sync --locked --no-group cpu --group cu126
uv run --locked --no-group cpu --group cu126 python 00_env_check/src/env_check.py
```

`CUDA tensor OK` を確認してください。各章のコマンドも `uv run --locked` の部分を `uv run --locked --no-group cpu --group cu126` に置き換えます。同期後に同じ環境を使い続ける場合は `uv run --no-sync python ...` でも実行できます。通常の `uv sync --locked` に戻すと CPU 版に切り替わります。

## サンプルを実行する

最初に 01 のテキスト生成を試す場合は、ルートから次のコマンドを実行します。

```sh
uv run --locked python 01_llm_inference/src/simple_generate.py
```

各章の README にある `src/...` のコマンドは、その章のディレクトリで実行します。どちらから実行しても同じ `.venv` を使い、入力や出力は各章のディレクトリを基準に扱います。

初回のモデルやデータセットの取得にはインターネット接続と空き容量が必要です。ローカルの学習データ、重み、生成物は Git の管理対象外です。特に SDXL や FLUX の学習には大きなメモリが必要です。

| 章 | 内容 | 最初に試す操作と必要なデータ |
| --- | --- | --- |
| [00](00_env_check/README.md) | 環境確認 | `src/env_check.py` で依存パッケージとデバイスを確認 |
| [01](01_llm_inference/README.md) | LLM 推論 | `src/simple_generate.py` で Qwen のテキスト生成 |
| [02](02_llm_finetune_trainer/README.md) | Trainer による学習 | `data/train.jsonl` と `data/valid.jsonl` を用意して `src/train.py` |
| [03](03_llm_lora_peft/README.md) | LLM の LoRA 学習 | 03 にも同じ形式の JSONL を用意して `src/train_lora.py` |
| [04](04_vit_image_classification/README.md) | ViT 画像分類 | `src/save_dataset_images.py` でデータを保存して `src/train.py` |
| [05](05_segformer_segmentation/README.md) | SegFormer 領域分割 | 既定では `src/train.py` が Hub からデータを取得 |
| [06](06_detr_object_detection/README.md) | DETR 物体検出 | `src/save_dataset_images.py` でデータを保存して `src/train.py` |
| [07](07_diffusers_inference/README.md) | Stable Diffusion 推論 | `src/text_to_image.py` の出力を `src/image_to_image.py` で再利用 |
| [08](08_diffusers_lora_train/README.md) | 画像生成の LoRA 学習 | `data/daifuku/` に学習画像を置いて `src/train_lora.py` |
| [09](09_rag_embedding_faiss/README.md) | FAISS 検索と RAG | `data/documents/` に UTF-8 の .txt や .md を置き、`src/build_index.py` の後に `src/search_index.py` |
| [10](10_llm_agent_tool_calling/README.md) | ツール呼び出し | `src/tool_calling_chat.py` でローカルのツールを利用 |
| [11](11_multimodal_vlm/README.md) | 画像とテキストの対話 | `data/images/sample.jpg` を用意して `src/qwen_vl_inference.py` |
| [12](12_controlnet_ip_adapter/README.md) | ControlNet と IP-Adapter | ControlNet 用に `data/images/sample.jpg`、IP-Adapter 用に `data/reference/reference.jpg` を用意 |
| [13](13_sdxl_flux_lora/README.md) | SDXL と FLUX の LoRA | `data/images/` に学習画像を置く。SDXL では必要に応じて `data/captions/` に説明文を置き、`src/dataset_utils.py` を実行 |

02 と 03 の JSONL は各行に `instruction` と `response` を持つ形式です。各章に記入例があります。04 と 06 では `src/config.py` の `USE_LOCAL_IMAGE_FOLDER` を `False` にすると、Hub からデータを直接読み込めます。

13 で [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) を使うには、モデルページで利用条件に同意し、アクセスできるアカウントで `uv run --locked hf auth login` を実行します。

## モデルをダウンロードせずに検証する

```sh
uv run --locked python tests/smoke.py
uv run --locked python -m unittest discover -s tests -v
```

最初のコマンドは 00〜13 の全スクリプトを章ごとに独立したプロセスで読み込み、学習設定、FAISS の保存と検索、FLUX の起動引数などを確認します。次のコマンドは小型の ViT、SegFormer、DETR を使い、学習再開と最良モデル復元の両方で全層の重みが一致するか検証します。

## 14 の追加依存

[14 MLOps](14_mlops/README.md) の FastAPI や ONNX をローカルで使う場合は `--extra mlops` を付けます。モデルを準備した後、ルートから API サーバーを起動できます。

```sh
uv run --locked --extra mlops uvicorn --app-dir 14_mlops/src inference_api:app
```

14 の Docker ビルドは独自の `requirements.txt` を参照します。

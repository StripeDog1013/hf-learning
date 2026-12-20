# 00 環境チェック

[リポジトリのセットアップ](../README.md)に従って uv を準備し、リポジトリのルートで実行します。

```sh
uv sync --locked
uv run --locked python 00_env_check/src/env_check.py
```

Python の実行ファイルとバージョン、PyTorch のデバイス、Transformers、Diffusers、Torchvision、Datasets、Accelerate、PEFT を確認します。モデルやデータセットは取得しません。

`CPU tensor OK` が出てコマンドが正常終了すれば基本チェック完了です。利用可能な GPU があれば `CUDA tensor OK` または `MPS tensor OK` も表示されます。

## 個別に確認する

この章のディレクトリで実行します。

```sh
uv run --locked python src/check_python.py
uv run --locked python src/check_torch.py
uv run --locked python src/check_transformers.py
uv run --locked python src/check_diffusers.py
```

## モデルを使って確認する

初回は Hugging Face Hub から各モデルをダウンロードします。

```sh
uv run --locked python src/check_llm.py
uv run --locked python src/check_sd.py
```

`check_llm.py` は Qwen の生成結果を表示します。`check_sd.py` は Stable Diffusion の生成画像を `00_env_check/outputs/sd_test.png` に保存します。

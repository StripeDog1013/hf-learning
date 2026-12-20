# 09 RAG + Embedding + FAISS

> [uv のセットアップ](../README.md)を済ませて、この章のディレクトリから実行してください。

## 概要

本セクションでは、RAG（Retrieval-Augmented Generation）を用いた検索拡張生成システムを実装する。

RAGは、LLM単体では持たない外部知識を検索し、その検索結果をプロンプトに含めることで、より正確な回答を生成する技術である。

本セクションでは以下を学習する。

* Embedding（文章のベクトル化）
* FAISSによる高速類似検索
* 文書チャンク分割
* RAGパイプライン構築
* LLMへのコンテキスト注入

---

## 前セクションとの違い

### 08 Diffusers LoRA Train

* 画像生成モデルを追加学習した
* モデルの重みを更新した

### 09 RAG

* モデルは学習しない
* 外部知識を検索して回答する
* 知識更新時に再学習が不要

RAGは「ファインチューニングの代替手段」として広く利用されている。

---

## RAGの全体構成

```text
文書
 ↓
チャンク分割
 ↓
Embedding
 ↓
FAISS Index作成
 ↓
質問
 ↓
Embedding
 ↓
類似検索
 ↓
検索結果をLLMへ入力
 ↓
回答生成
```

---

## フォルダ構成

```text
09_rag_embedding_faiss/
├─ README.md
├─ data/
│   └─ documents/
├─ models/
├─ outputs/
│   └─ faiss_index/
├─ checkpoints/
└─ src/
   ├─ config.py
   ├─ utils.py
   ├─ faiss_index.py
   ├─ retrieval.py
   ├─ build_index.py
   ├─ search_index.py
   └─ rag_chat.py
```

---

## 使用環境

`uv sync --locked` で FAISS の CPU 版もインストールされます。埋め込みと文章生成には PyTorch が検出した CUDA、MPS または CPU を使います。

---

## GPU設定

複数GPU環境では、意図しないGPU利用を防ぐため、`CUDA_VISIBLE_DEVICES` を利用する。

```python
PHYSICAL_CUDA_ID = 0
USE_CUDA_VISIBLE_DEVICES = True
CUDA_ID = 0
```

`src/config.py` で設定します。シェルで `CUDA_VISIBLE_DEVICES` が指定されている場合は、その値が優先されます。

---

## Embeddingモデル

使用モデル：

```text
intfloat/multilingual-e5-small
```

特徴：

* 日本語対応
* 多言語対応
* 軽量
* 高速

E5系モデルではprefixを付与する。

```text
query: 質問文
passage: 文書
```

---

## LLMモデル

使用モデル：

```text
Qwen/Qwen2.5-1.5B-Instruct
```

用途：

* RAG回答生成
* 日本語対応
* GPUメモリ消費が比較的小さい

---

## 実行手順

### 1. 文書配置

```text
data/documents/
└─ sample.md
```

例：

```md
RAGはRetrieval-Augmented Generationの略です。
外部文書を検索し、その内容をLLMに与えて回答を生成します。
```

---

### 2. FAISS Index作成

```bash
uv run --locked python src/build_index.py
```

生成：

```text
outputs/faiss_index/
├─ index.faiss
└─ metadata.json
```

---

### 3. 類似検索

```bash
uv run --locked python src/search_index.py
```

質問例：

```text
RAGとは何ですか？
```

---

### 4. RAGチャット

```bash
uv run --locked python src/rag_chat.py
```

終了：

```text
q
```

---

## 各ファイルの役割

### config.py

* パラメータ管理
* パス管理
* GPU設定

### [hf_learning.device](../src/hf_learning/device.py)

* CUDA/MPS/CPU管理
* GPU情報表示
* Seed固定

### utils.py

* 文書読込
* チャンク分割

JSON の保存と読み込みは [hf_learning.utils](../src/hf_learning/utils.py) を使います。

### faiss_index.py

FAISSのインデックスを保存し、内積で類似検索する。macOSではPyTorchとFAISSが同梱するOpenMPの競合を避けるため、FAISSだけを別プロセスで実行する。起動コマンドは全OSで共通。

### retrieval.py

文書と質問を同じモデルでベクトル化し、FAISSで類似度の高い文書を検索する。

### build_index.py

文書をEmbedding化し、FAISS Indexを作成する。

```text
文書 → Embedding → Index
```

### search_index.py

質問文から関連文書を検索する。

```text
質問 → 検索
```

### rag_chat.py

検索結果をLLMに渡して回答を生成する。

```text
質問 → 検索 → 生成
```

---

## 学習ポイント

本セクションで重要なのは、

「LLMは知識を覚えさせるだけではない」

という考え方である。

RAGでは、

* モデルを再学習しなくても知識更新できる
* 社内文書や独自データを利用できる
* 幻覚（Hallucination）を低減できる

という利点がある。

現在の生成AIシステムでは、RAGは極めて重要な技術となっている。

---

## 次セクション

### 10 LLM Agent + Tool Calling

次のセクションでは、

* ツール呼び出し
* 関数呼び出し
* Agent
* 自律的なLLM

を学習し、LLMを「行動できるAI」へ発展させる。

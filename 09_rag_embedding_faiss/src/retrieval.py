"""インデックス作成と検索で同じ埋め込み処理を使用する。"""

from config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    NORMALIZE_EMBEDDINGS,
    QUERY_PREFIX,
    TOP_K,
)

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from faiss_index import search_faiss_index
from hf_learning.utils import load_json


def mean_pooling(
    model_output,
    attention_mask,
):
    token_embeddings = model_output.last_hidden_state

    input_mask_expanded = (
        attention_mask
        .unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )

    return torch.sum(
        token_embeddings * input_mask_expanded,
        dim=1,
    ) / torch.clamp(
        input_mask_expanded.sum(dim=1),
        min=1e-9,
    )


def load_embedding_model(
    device: torch.device,
):
    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        EMBEDDING_MODEL_NAME
    )

    model.to(device)
    model.eval()

    return tokenizer, model


@torch.no_grad()
def encode_texts(
    texts: list[str],
    tokenizer,
    model,
    device: torch.device,
) -> np.ndarray:

    embeddings = []

    for start in range(
        0,
        len(texts),
        EMBEDDING_BATCH_SIZE,
    ):
        batch_texts = texts[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=EMBEDDING_MAX_LENGTH,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        batch_embeddings = mean_pooling(
            outputs,
            inputs["attention_mask"],
        )

        if NORMALIZE_EMBEDDINGS:
            batch_embeddings = F.normalize(
                batch_embeddings,
                p=2,
                dim=1,
            )

        embeddings.append(
            batch_embeddings.cpu().numpy()
        )

    return np.vstack(embeddings).astype("float32")


def load_metadata() -> list[dict]:
    for path in (FAISS_INDEX_PATH, METADATA_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. Please run build_index.py first.")
    return load_json(METADATA_PATH)


def search(
    query: str,
    metadata: list[dict],
    tokenizer,
    model,
    device: torch.device,
    top_k: int = TOP_K,
) -> list[dict]:

    query_embedding = encode_texts(
        [QUERY_PREFIX + query], tokenizer, model, device
    )

    scores, indices = search_faiss_index(
        FAISS_INDEX_PATH,
        query_embedding,
        top_k,
    )

    results = []

    for rank, idx in enumerate(indices[0]):

        if idx < 0:
            continue

        item = metadata[int(idx)].copy()

        item["rank"] = rank + 1
        item["score"] = float(scores[0][rank])

        results.append(item)

    return results

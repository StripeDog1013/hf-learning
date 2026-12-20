"""FAISS のインデックス作成と検索。ワーカーで PyTorch を読み込まない。"""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


def _run(function, *args):
    # macOS の PyTorch と FAISS に同梱された libomp は同一プロセスで併用できない。
    if sys.platform == "darwin":
        from loky import get_reusable_executor

        worker = get_reusable_executor(max_workers=1)
        return worker.submit(function, *args).result()
    return function(*args)


def _write_index(path: Path, embeddings: np.ndarray) -> None:
    import faiss

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(path))
    _read_index.cache_clear()


@lru_cache(maxsize=1)
def _read_index(path: Path):
    import faiss

    return faiss.read_index(str(path))


def _search(path: Path, query: np.ndarray, top_k: int):
    return _read_index(path).search(query, top_k)


def build_faiss_index(path: Path, embeddings: np.ndarray) -> None:
    _run(_write_index, path, embeddings)


def search_faiss_index(path: Path, query: np.ndarray, top_k: int):
    return _run(_search, path, query, top_k)

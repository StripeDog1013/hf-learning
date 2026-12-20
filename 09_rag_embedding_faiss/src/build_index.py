from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CUDA_ID,
    EMBEDDING_MODEL_NAME,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    PASSAGE_PREFIX,
    SEED,
    create_dirs,
)

from faiss_index import build_faiss_index
from retrieval import encode_texts, load_embedding_model
from hf_learning.device import get_torch_device, print_device_info, set_seed
from hf_learning.utils import print_header, save_json
from utils import load_documents, split_text


def build_chunks(
    documents: list[dict],
) -> tuple[list[str], list[dict]]:

    texts = []
    metadata = []

    for doc_id, document in enumerate(documents):

        source = document["source"]
        text = document["text"]

        chunks = split_text(
            text=text,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        for chunk_id, chunk in enumerate(chunks):

            texts.append(
                PASSAGE_PREFIX + chunk
            )

            metadata.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "source": source,
                    "text": chunk,
                }
            )

    return texts, metadata


def main():

    print_header("Build FAISS Index")

    create_dirs()
    set_seed(SEED, deterministic_cudnn=True)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    documents = load_documents()

    if len(documents) == 0:
        raise RuntimeError(
            "No documents found. "
            "Please add .txt or .md files "
            "to data/documents/"
        )

    print(
        f"\nLoaded documents: "
        f"{len(documents)}"
    )

    texts, metadata = build_chunks(
        documents
    )

    if len(texts) == 0:
        raise RuntimeError(
            "No text chunks were created."
        )

    print(
        f"Created chunks: "
        f"{len(texts)}"
    )

    tokenizer, model = load_embedding_model(
        device=device
    )

    print(
        f"\nEmbedding model: "
        f"{EMBEDDING_MODEL_NAME}"
    )

    embeddings = encode_texts(
        texts=texts,
        tokenizer=tokenizer,
        model=model,
        device=device,
    )

    print(
        f"Embeddings shape: "
        f"{embeddings.shape}"
    )

    build_faiss_index(FAISS_INDEX_PATH, embeddings)

    save_json(
        metadata,
        METADATA_PATH,
    )

    print(
        f"\nSaved FAISS index: "
        f"{FAISS_INDEX_PATH}"
    )

    print(
        f"Saved metadata: "
        f"{METADATA_PATH}"
    )

    print("\nBuild finished.")


if __name__ == "__main__":
    main()

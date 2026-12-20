from config import (
    CUDA_ID,
    SEED,
    TOP_K,
)

from retrieval import load_embedding_model, load_metadata, search
from hf_learning.device import get_torch_device, print_device_info, set_seed
from hf_learning.utils import print_header


def print_results(
    query: str,
    results: list[dict],
):

    print_header("Search Results")

    print(f"Query: {query}")

    for item in results:
        print("\n" + "-" * 60)
        print(
            f"Rank : {item['rank']}"
        )
        print(
            f"Score: {item['score']:.4f}"
        )
        print(
            f"Source: {item['source']}"
        )
        print(
            f"Chunk ID: {item['chunk_id']}"
        )
        print("\nText:")
        print(item["text"])


def main():

    print_header("FAISS Search")

    set_seed(SEED, deterministic_cudnn=True)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    metadata = load_metadata()
    print(
        f"Loaded metadata: "
        f"{len(metadata)}"
    )

    tokenizer, model = load_embedding_model(
        device=device
    )

    query = input(
        "\n質問を入力してください: "
    ).strip()

    if not query:
        raise ValueError(
            "Query is empty."
        )

    results = search(
        query=query,
        metadata=metadata,
        tokenizer=tokenizer,
        model=model,
        device=device,
        top_k=TOP_K,
    )

    print_results(
        query=query,
        results=results,
    )


if __name__ == "__main__":
    main()

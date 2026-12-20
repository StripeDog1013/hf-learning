from config import (
    CUDA_ID,
    DO_SAMPLE,
    EMBEDDING_MODEL_NAME,
    GENERATION_MODEL_NAME,
    MAX_CONTEXT_CHARS,
    MAX_NEW_TOKENS,
    SEED,
    TEMPERATURE,
    TOP_K,
    TOP_P,
)

import torch

from retrieval import load_embedding_model, load_metadata, search
from hf_learning.device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
    set_seed,
)
from hf_learning.llm import generate_completion, load_causal_lm
from hf_learning.utils import print_header


def load_generation_model(device: torch.device):
    return load_causal_lm(GENERATION_MODEL_NAME, device)


def build_context_text(
    contexts: list[dict],
) -> str:

    context_blocks = []

    total_length = 0

    for item in contexts:

        block = (
            f"[Source {item['rank']}]\n"
            f"file: {item['source']}\n"
            f"text:\n{item['text']}\n"
        )

        if total_length + len(block) > MAX_CONTEXT_CHARS:
            break

        context_blocks.append(block)
        total_length += len(block)

    return "\n".join(context_blocks)


def build_prompt(
    query: str,
    context_text: str,
) -> str:

    prompt = f"""あなたはRAGシステムの回答アシスタントです。
以下の参考情報だけを根拠に、ユーザーの質問に日本語で答えてください。

参考情報に答えがない場合は、
「参考情報だけでは分かりません」と答えてください。

# 参考情報
{context_text}

# 質問
{query}

# 回答
"""

    return prompt


def generate_answer(prompt: str, tokenizer, model, device: torch.device) -> str:
    return generate_completion(
        prompt,
        tokenizer,
        model,
        device,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=DO_SAMPLE,
        temperature=TEMPERATURE,
        top_p=TOP_P,
    ).strip()


def print_contexts(
    contexts: list[dict],
):

    print_header("Retrieved Contexts")

    for item in contexts:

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
        print("\nText:")
        print(item["text"])


def main():

    print_header("RAG Chat")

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

    print(
        f"\nEmbedding model: "
        f"{EMBEDDING_MODEL_NAME}"
    )

    embedding_tokenizer, embedding_model = (
        load_embedding_model(
            device=device
        )
    )

    print(
        f"Generation model: "
        f"{GENERATION_MODEL_NAME}"
    )

    generation_tokenizer, generation_model = (
        load_generation_model(
            device=device
        )
    )

    while True:

        query = input(
            "\n質問を入力してください "
            "(終了: q): "
        ).strip()

        if query.lower() in ["q", "quit", "exit"]:
            print("\n終了します。")
            break

        if not query:
            continue

        contexts = search(
            query=query,
            metadata=metadata,
            tokenizer=embedding_tokenizer,
            model=embedding_model,
            device=device,
            top_k=TOP_K,
        )

        print_contexts(
            contexts
        )

        context_text = build_context_text(
            contexts
        )

        prompt = build_prompt(
            query=query,
            context_text=context_text,
        )

        answer = generate_answer(
            prompt=prompt,
            tokenizer=generation_tokenizer,
            model=generation_model,
            device=device,
        )

        print_header("RAG Answer")
        print(answer)

        clear_cuda_cache()


if __name__ == "__main__":
    main()

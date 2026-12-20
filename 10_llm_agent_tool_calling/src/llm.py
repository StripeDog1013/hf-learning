"""各エージェントで共通のモデル読み込みとテキスト生成。"""

from config import DO_SAMPLE, MAX_NEW_TOKENS, MODEL_NAME, TEMPERATURE, TOP_P

import torch
from hf_learning.llm import generate_completion, load_causal_lm


def load_llm(device: torch.device):
    return load_causal_lm(MODEL_NAME, device)


def generate_text(
    prompt: str,
    tokenizer,
    model,
    device: torch.device,
    max_new_tokens: int = MAX_NEW_TOKENS,
    min_new_tokens: int = 0,
) -> str:

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": DO_SAMPLE,
    }

    if DO_SAMPLE:
        generate_kwargs["temperature"] = TEMPERATURE
        generate_kwargs["top_p"] = TOP_P

    return generate_completion(prompt, tokenizer, model, device, **generate_kwargs).strip()

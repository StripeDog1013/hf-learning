"""各エージェントで共通のモデル読み込みとテキスト生成。"""

from config import DO_SAMPLE, MAX_NEW_TOKENS, MODEL_NAME, TEMPERATURE, TOP_P

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_llm(
    device: torch.device,
):
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=(
            torch.float16
            if device.type == "cuda"
            else torch.float32
        ),
    )

    model.to(device)
    model.eval()

    return tokenizer, model


@torch.no_grad()
def generate_text(
    prompt: str,
    tokenizer,
    model,
    device: torch.device,
    max_new_tokens: int = MAX_NEW_TOKENS,
    min_new_tokens: int = 0,
) -> str:

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "min_new_tokens": min_new_tokens,
        "do_sample": DO_SAMPLE,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if DO_SAMPLE:
        generate_kwargs["temperature"] = TEMPERATURE
        generate_kwargs["top_p"] = TOP_P

    outputs = model.generate(
        **inputs,
        **generate_kwargs,
    )

    generated_tokens = outputs[
        0,
        inputs["input_ids"].shape[1]:,
    ]

    text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return text.strip()

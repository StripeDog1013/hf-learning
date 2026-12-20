"""通常生成、ストリーミング、ベンチマークの共通設定。"""

from config import MAX_NEW_TOKENS, REPETITION_PENALTY, TEMPERATURE, TOP_K, TOP_P


def chat_inputs(tokenizer, user_prompt: str, device: str):
    messages = [
        {"role": "system", "content": "あなたは親切で簡潔に回答するAIアシスタントです。"},
        {"role": "user", "content": user_prompt},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)


def generation_kwargs(tokenizer) -> dict:
    return {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": True,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "top_k": TOP_K,
        "repetition_penalty": REPETITION_PENALTY,
        "pad_token_id": tokenizer.eos_token_id,
    }

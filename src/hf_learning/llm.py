"""テキスト生成モデルの読み込みと、プロンプトに続く部分の生成。"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_tokenizer(model_path: str, *, trust_remote_code: bool, pad_to_eos: bool):
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code
    )
    if pad_to_eos and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(
    model_path: str,
    device: str | torch.device,
    *,
    use_fp16: bool = True,
    trust_remote_code: bool = False,
    pad_to_eos: bool = False,
):
    tokenizer = load_tokenizer(
        model_path, trust_remote_code=trust_remote_code, pad_to_eos=pad_to_eos
    )
    fp16 = use_fp16 and torch.device(device).type == "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        dtype=torch.float16 if fp16 else torch.float32,
    )
    model.to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate_completion(
    prompt: str, tokenizer, model, device: str | torch.device, **generation_kwargs
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    generation_kwargs.setdefault("pad_token_id", tokenizer.eos_token_id)
    outputs = model.generate(**inputs, **generation_kwargs)
    generated = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)

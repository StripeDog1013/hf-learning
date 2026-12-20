import torch

from config import CUDA_ID
from hf_learning.device import get_device, print_device_info
from generation import chat_inputs, generation_kwargs
from load_model import load_llm


def generate_chat_response(user_prompt: str) -> str:
    tokenizer, model = load_llm()
    device = get_device(cuda_id=CUDA_ID)

    inputs = chat_inputs(tokenizer, user_prompt, device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs(tokenizer))

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]

    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    return response.strip()


def main() -> None:
    print_device_info(cuda_id=CUDA_ID)

    user_prompt = "TransformerのSelf-Attentionを初心者向けに簡潔に説明してください。"

    print("\n=== User Prompt ===")
    print(user_prompt)

    response = generate_chat_response(user_prompt)

    print("\n=== Assistant Response ===")
    print(response)


if __name__ == "__main__":
    main()

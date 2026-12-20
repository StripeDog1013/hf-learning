from config import CUDA_ID
from hf_learning.device import get_device, print_device_info
from hf_learning.llm import generate_completion
from generation import generation_kwargs
from load_model import load_llm


def generate_text(prompt: str) -> str:
    tokenizer, model = load_llm()
    return generate_completion(
        prompt, tokenizer, model, get_device(CUDA_ID), **generation_kwargs(tokenizer)
    )


def main() -> None:
    print_device_info(cuda_id=CUDA_ID)

    prompt = "Pythonでリスト内包表記を使うメリットを簡潔に説明してください。"

    print("\n=== Prompt ===")
    print(prompt)

    generated_text = generate_text(prompt)

    print("\n=== Generated Text ===")
    print(generated_text)


if __name__ == "__main__":
    main()

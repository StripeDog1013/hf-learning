from transformers import pipeline

from hf_learning.device import get_torch_device

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    print("=== LLM Inference Check ===")

    device = get_torch_device()
    print(f"Using device: {device.type.upper()}")

    pipe = pipeline(
        "text-generation",
        model=MODEL_NAME,
        device=device,
    )

    prompt = "こんにちは。あなたは何ができますか？"

    result = pipe(
        prompt,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.7,
    )

    print("\n--- Prompt ---")
    print(prompt)

    print("\n--- Output ---")
    print(result[0]["generated_text"])


if __name__ == "__main__":
    main()

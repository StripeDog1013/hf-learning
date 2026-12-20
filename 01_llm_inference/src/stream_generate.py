import threading

from transformers import TextIteratorStreamer

from config import CUDA_ID
from hf_learning.device import get_device, print_device_info
from generation import chat_inputs, generation_kwargs
from load_model import load_llm


def stream_chat_response(user_prompt: str) -> None:
    tokenizer, model = load_llm()
    device = get_device(cuda_id=CUDA_ID)

    inputs = chat_inputs(tokenizer, user_prompt, device)

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    thread = threading.Thread(
        target=model.generate,
        kwargs={**inputs, **generation_kwargs(tokenizer), "streamer": streamer},
    )

    thread.start()

    for text in streamer:
        print(text, end="", flush=True)

    thread.join()
    print()


def main() -> None:
    print_device_info(cuda_id=CUDA_ID)

    user_prompt = "PyTorchでGPUを使うメリットを初心者向けに簡潔に説明してください。"

    print("\n=== User Prompt ===")
    print(user_prompt)

    print("\n=== Assistant Response ===")
    stream_chat_response(user_prompt)


if __name__ == "__main__":
    main()

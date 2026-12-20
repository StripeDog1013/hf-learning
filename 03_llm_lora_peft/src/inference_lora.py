from config import CUDA_ID
from hf_learning.device import get_device, print_device_info
from hf_learning.instruction import build_prompt
from hf_learning.llm import generate_completion
from load_model import load_lora_model

MAX_NEW_TOKENS = 64
REPETITION_PENALTY = 1.2


def generate_response(instruction: str) -> str:
    tokenizer, model = load_lora_model()
    return generate_completion(
        build_prompt(instruction),
        tokenizer,
        model,
        get_device(CUDA_ID),
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=REPETITION_PENALTY,
    ).strip()


def main() -> None:
    print_device_info(cuda_id=CUDA_ID)

    instruction = "猫は卵を産みますか？"

    print("\n=== Instruction ===")
    print(instruction)

    response = generate_response(instruction)

    print("\n=== Response ===")
    print(response)


if __name__ == "__main__":
    main()

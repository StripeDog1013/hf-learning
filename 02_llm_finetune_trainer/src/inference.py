from config import CUDA_ID
from hf_learning.device import get_device, print_device_info
from hf_learning.instruction import build_prompt
from hf_learning.llm import generate_completion
from load_model import load_finetuned_model

MAX_NEW_TOKENS = 128
TEMPERATURE = 0.7
TOP_P = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.1


def generate_response(instruction: str) -> str:
    tokenizer, model = load_finetuned_model()
    return generate_completion(
        build_prompt(instruction),
        tokenizer,
        model,
        get_device(CUDA_ID),
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=True,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=REPETITION_PENALTY,
    ).strip()


def main() -> None:
    print_device_info(cuda_id=CUDA_ID)

    instruction = "猫とは？"

    print("\n=== Instruction ===")
    print(instruction)

    response = generate_response(instruction)

    print("\n=== Response ===")
    print(response)


if __name__ == "__main__":
    main()

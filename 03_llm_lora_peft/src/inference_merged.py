import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import CUDA_ID, OUTPUT_DIR
from hf_learning.device import get_device
from hf_learning.instruction import build_prompt

MODEL_PATH = f"{OUTPUT_DIR}/merged_model"


def main() -> None:
    device = get_device(cuda_id=CUDA_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float32
    ).to(device)
    model.eval()

    prompt = build_prompt("猫とは？")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)

    print(tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()

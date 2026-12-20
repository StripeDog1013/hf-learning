import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM

from config import CUDA_ID, MODEL_NAME, OUTPUT_DIR, TRUST_REMOTE_CODE
from hf_learning.device import get_device
from hf_learning.llm import load_tokenizer

LORA_PATH = f"{OUTPUT_DIR}/final_lora"


def load_base_model():
    print(f"Loading base model: {MODEL_NAME}")
    return AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, trust_remote_code=TRUST_REMOTE_CODE, dtype=torch.float32
    )


def load_llm():
    tokenizer = load_tokenizer(
        MODEL_NAME, trust_remote_code=TRUST_REMOTE_CODE, pad_to_eos=True
    )
    # 学習用モデルのデバイス配置は LoRA 適用後に Trainer が行う。
    return tokenizer, load_base_model()


def load_lora_model():
    device = get_device(CUDA_ID)
    tokenizer = load_tokenizer(
        LORA_PATH, trust_remote_code=TRUST_REMOTE_CODE, pad_to_eos=True
    )
    base_model = load_base_model()
    print(f"Loading LoRA adapter: {LORA_PATH}")
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.to(device)
    model.eval()
    return tokenizer, model

from config import CUDA_ID, MODEL_NAME, OUTPUT_DIR, TRUST_REMOTE_CODE, USE_FP16
from hf_learning.device import get_device
from hf_learning.llm import load_causal_lm


def load_llm():
    print(f"Loading model: {MODEL_NAME}")
    tokenizer, model = load_causal_lm(
        MODEL_NAME,
        get_device(CUDA_ID),
        trust_remote_code=TRUST_REMOTE_CODE,
        use_fp16=USE_FP16,
        pad_to_eos=True,
    )
    model.train()
    return tokenizer, model


def load_finetuned_model():
    model_path = f"{OUTPUT_DIR}/final_model"
    print(f"Loading fine-tuned model: {model_path}")
    return load_causal_lm(
        model_path,
        get_device(CUDA_ID),
        trust_remote_code=TRUST_REMOTE_CODE,
        use_fp16=False,
        pad_to_eos=True,
    )

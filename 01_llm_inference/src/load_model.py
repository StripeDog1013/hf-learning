from config import CUDA_ID, MODEL_NAME, TRUST_REMOTE_CODE, USE_FP16
from hf_learning.device import get_device
from hf_learning.llm import load_causal_lm


def load_llm():
    print(f"Loading model: {MODEL_NAME}")
    return load_causal_lm(
        MODEL_NAME,
        get_device(CUDA_ID),
        trust_remote_code=TRUST_REMOTE_CODE,
        use_fp16=USE_FP16,
    )

import os
import time

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

from config import (
    ONNX_MODEL_NAME,
    ONNX_MODEL_PATH,
)
from utils import (
    print_header,
)


TEXT = (
    "This is an ONNX Runtime inference example."
)


def load_session():

    providers = []

    available = ort.get_available_providers()

    if "CUDAExecutionProvider" in available:
        providers.append(
            "CUDAExecutionProvider"
        )

    providers.append(
        "CPUExecutionProvider"
    )

    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        providers=providers,
    )

    return session


def main():

    print_header(
        "ONNX Runtime Inference"
    )

    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(
            ONNX_MODEL_PATH
        )

    tokenizer = AutoTokenizer.from_pretrained(
        ONNX_MODEL_NAME
    )

    session = load_session()

    print()

    print("Providers")

    print(session.get_providers())

    encoded = tokenizer(
        TEXT,
        return_tensors="np",
    )

    inputs = {
        "input_ids":
            encoded["input_ids"].astype(
                np.int64
            ),
        "attention_mask":
            encoded[
                "attention_mask"
            ].astype(
                np.int64
            ),
    }

    start = time.perf_counter()

    outputs = session.run(
        None,
        inputs,
    )

    elapsed = (
        time.perf_counter()
        - start
    )

    print()

    print("Inference Time")

    print(
        f"{elapsed*1000:.2f} ms"
    )

    print()

    print("Output")

    print(
        outputs[0].shape
    )


if __name__ == "__main__":
    main()
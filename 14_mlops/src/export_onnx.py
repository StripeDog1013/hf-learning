import os

from config import (
    MODEL_DIR,
    ONNX_MODEL_NAME,
    ONNX_MODEL_PATH,
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from transformers import (
    AutoModel,
    AutoTokenizer,
)

from hf_learning.utils import print_header

def load_model():

    tokenizer = AutoTokenizer.from_pretrained(
        ONNX_MODEL_NAME,
    )

    model = AutoModel.from_pretrained(
        ONNX_MODEL_NAME,
    )

    model.eval()

    return tokenizer, model


def export_model(
    tokenizer,
    model,
):

    text = (
        "This is an ONNX export example."
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.onnx.export(
        model,
        (
            inputs["input_ids"],
            inputs["attention_mask"],
        ),
        ONNX_MODEL_PATH,
        input_names=[
            "input_ids",
            "attention_mask",
        ],
        output_names=[
            "last_hidden_state",
        ],
        dynamic_axes={
            "input_ids": {
                0: "batch",
                1: "sequence",
            },
            "attention_mask": {
                0: "batch",
                1: "sequence",
            },
            "last_hidden_state": {
                0: "batch",
                1: "sequence",
            },
        },
        opset_version=17,
        do_constant_folding=True,
    )


def main():

    print_header(
        "Export ONNX"
    )

    tokenizer, model = load_model()

    export_model(
        tokenizer,
        model,
    )

    print()

    print("Saved")

    print(ONNX_MODEL_PATH)


if __name__ == "__main__":
    main()
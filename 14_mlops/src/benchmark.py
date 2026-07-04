import os
import time

from config import (
    LLM_MODEL_NAME,
    NUM_BENCHMARK_RUNS,
    SEED,
)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from utils import (
    print_header,
    set_seed,
)

PROMPT = "What is machine learning?"


def load_model(
    device: torch.device,
):
    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_NAME,
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
    )

    model.to(device)
    model.eval()

    return tokenizer, model


def benchmark(
    tokenizer,
    model,
    device: torch.device,
):
    inputs = tokenizer(
        PROMPT,
        return_tensors="pt",
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    # Warm-up
    with torch.no_grad():
        _ = model.generate(
            **inputs,
            max_new_tokens=32,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_times = []

    for _ in range(NUM_BENCHMARK_RUNS):

        start = time.perf_counter()

        with torch.no_grad():

            _ = model.generate(
                **inputs,
                max_new_tokens=32,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = (
            time.perf_counter()
            - start
        )

        elapsed_times.append(elapsed)

    average = (
        sum(elapsed_times)
        / len(elapsed_times)
    )

    return {
        "average": average,
        "minimum": min(elapsed_times),
        "maximum": max(elapsed_times),
    }


def benchmark_device(
    device_name: str,
):

    if (
        device_name == "cuda"
        and not torch.cuda.is_available()
    ):
        print("CUDA unavailable.")
        return

    if (
        device_name == "mps"
        and (
            not hasattr(
                torch.backends,
                "mps",
            )
            or not torch.backends.mps.is_available()
        )
    ):
        print("MPS unavailable.")
        return

    device = torch.device(
        device_name
    )

    print_header(
        device_name.upper()
    )

    tokenizer, model = load_model(
        device,
    )

    result = benchmark(
        tokenizer,
        model,
        device,
    )

    print(
        f"Average : {result['average']:.4f} sec"
    )

    print(
        f"Minimum : {result['minimum']:.4f} sec"
    )

    print(
        f"Maximum : {result['maximum']:.4f} sec"
    )


def main():

    print_header(
        "Benchmark"
    )

    set_seed(SEED)

    benchmark_device(
        "cpu"
    )

    benchmark_device(
        "cuda"
    )

    benchmark_device(
        "mps"
    )


if __name__ == "__main__":
    main()
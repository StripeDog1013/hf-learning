"""ファイルとカメラの両方で使う Qwen2.5-VL の推論処理。"""

from config import DO_SAMPLE, MAX_NEW_TOKENS, QWEN_VL_MODEL_NAME, TEMPERATURE, TOP_P

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def load_qwen_vl_model(
    device: torch.device,
):

    processor = AutoProcessor.from_pretrained(
        QWEN_VL_MODEL_NAME
    )

    model = (
        Qwen2_5_VLForConditionalGeneration
        .from_pretrained(
            QWEN_VL_MODEL_NAME,
            dtype=(
                torch.float16
                if device.type == "cuda"
                else torch.float32
            ),
            device_map=None,
        )
    )

    model.to(device)
    model.eval()

    return processor, model


def build_messages(
    question: str,
    image_count: int,
):

    content = []

    for _ in range(image_count):
        content.append(
            {
                "type": "image",
            }
        )

    content.append(
        {
            "type": "text",
            "text": question,
        }
    )

    messages = [
        {
            "role": "user",
            "content": content,
        }
    ]

    return messages


@torch.no_grad()
def generate_answer(
    images,
    question: str,
    processor,
    model,
    device: torch.device,
) -> str:

    messages = build_messages(
        question=question,
        image_count=len(images),
    )

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text],
        images=images,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    generate_kwargs = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "pad_token_id": (
            processor.tokenizer.eos_token_id
        ),
    }

    if DO_SAMPLE:
        generate_kwargs["temperature"] = TEMPERATURE
        generate_kwargs["top_p"] = TOP_P

    outputs = model.generate(
        **inputs,
        **generate_kwargs,
    )

    generated_tokens = outputs[
        0,
        inputs["input_ids"].shape[1]:,
    ]

    answer = processor.tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return answer.strip()

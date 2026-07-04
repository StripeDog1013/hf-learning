import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import (
    CUDA_ID,
    LLM_MODEL_NAME,
    PHYSICAL_CUDA_ID,
    USE_CUDA_VISIBLE_DEVICES,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_CUDA_ID)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from device import get_torch_device, print_device_info
from utils import print_header


model_state = {}


class ChatRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=2000,
    )
    max_new_tokens: int = Field(
        128,
        ge=1,
        le=512,
    )
    temperature: float = Field(
        0.7,
        ge=0.0,
        le=2.0,
    )
    top_p: float = Field(
        0.9,
        ge=0.0,
        le=1.0,
    )


class ChatResponse(BaseModel):
    response: str


def load_model():
    print_header("Loading Model")

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_NAME,
    )

    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        torch_dtype=(
            torch.float16
            if device.type == "cuda"
            else torch.float32
        ),
    )

    model.to(device)
    model.eval()

    print("Model loaded.")

    return tokenizer, model, device


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokenizer, model, device = load_model()

    model_state["tokenizer"] = tokenizer
    model_state["model"] = model
    model_state["device"] = device

    yield

    model_state.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="HF Learning API",
    version="1.0",
    lifespan=lifespan,
)


def generate_text(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    tokenizer = model_state["tokenizer"]
    model = model_state["model"]
    device = model_state["device"]

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }

    if temperature > 0:
        generate_kwargs["do_sample"] = True
        generate_kwargs["temperature"] = temperature
        generate_kwargs["top_p"] = top_p
    else:
        generate_kwargs["do_sample"] = False

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            **generate_kwargs,
        )

    generated = outputs[
        0,
        inputs["input_ids"].shape[1]:,
    ]

    response = tokenizer.decode(
        generated,
        skip_special_tokens=True,
    )

    return response.strip()


@app.get("/")
def root():
    return {
        "message": "HF Learning API",
        "model": LLM_MODEL_NAME,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": bool(model_state),
    }


@app.post(
    "/generate",
    response_model=ChatResponse,
)
def generate(
    request: ChatRequest,
):
    try:
        response = generate_text(
            prompt=request.prompt,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_p=request.top_p,
        )

        return ChatResponse(
            response=response
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )
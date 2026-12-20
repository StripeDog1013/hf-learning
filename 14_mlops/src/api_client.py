import requests

from config import (
    API_HOST,
    API_PORT,
)
from hf_learning.utils import print_header


API_URL = (
    f"http://{API_HOST}:{API_PORT}/generate"
)


def call_generate_api(
    prompt: str,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> dict:

    payload = {
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }

    response = requests.post(
        API_URL,
        json=payload,
        timeout=120,
    )

    response.raise_for_status()

    return response.json()


def main():

    print_header("API Client")

    prompt = input(
        "Prompt: "
    ).strip()

    if not prompt:
        prompt = "AIとは何ですか？"

    result = call_generate_api(
        prompt=prompt,
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.9,
    )

    print_header("Response")
    print(
        result["response"]
    )


if __name__ == "__main__":
    main()
from config import (
    CUDA_ID,
    DEFAULT_IMAGE,
    MAX_IMAGE_SIZE,
    QWEN_VL_MODEL_NAME,
    OUTPUT_DIR,
    SEED,
    create_dirs,
)

from qwen_vl import generate_answer, load_qwen_vl_model
from hf_learning.device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
    set_seed,
)
from hf_learning.images import load_image, print_image_info, resize_keep_aspect
from hf_learning.utils import print_header, save_log


def main():

    print_header("Qwen2.5-VL Inference")

    create_dirs()
    set_seed(SEED, deterministic_cudnn=True)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    if not DEFAULT_IMAGE.exists():
        raise FileNotFoundError(
            f"Image not found: {DEFAULT_IMAGE}\n"
            "Please place an image at "
            "data/images/sample.jpg"
        )

    image = load_image(
        DEFAULT_IMAGE
    )

    print_header("Original Image")
    print_image_info(
        image
    )

    image = resize_keep_aspect(
        image,
        MAX_IMAGE_SIZE,
    )

    print_header("Resized Image")
    print_image_info(
        image
    )

    processor, model = load_qwen_vl_model(
        device=device
    )

    messages = []

    while True:

        question = input(
            "\n画像について質問してください "
            "(終了: q): "
        ).strip()

        if question.lower() in [
            "q",
            "quit",
            "exit",
        ]:
            print("\n終了します。")
            break

        if not question:
            continue

        answer = generate_answer(
            images=[image],
            question=question,
            processor=processor,
            model=model,
            device=device,
        )

        print_header("Answer")
        print(answer)

        messages.append(
            {
                "model": QWEN_VL_MODEL_NAME,
                "image": str(DEFAULT_IMAGE),
                "question": question,
                "answer": answer,
            }
        )

        clear_cuda_cache()

    log_path = save_log(
        messages,
        OUTPUT_DIR,
        prefix="qwen_vl_inference",
    )

    print(f"\nSaved chat log: {log_path}")


if __name__ == "__main__":
    main()

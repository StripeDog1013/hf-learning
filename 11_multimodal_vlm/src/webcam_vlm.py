from config import (
    CUDA_ID,
    MAX_IMAGE_SIZE,
    QWEN_VL_MODEL_NAME,
    OUTPUT_DIR,
    SEED,
    create_dirs,
)

import cv2
from PIL import Image

from qwen_vl import generate_answer, load_qwen_vl_model
from hf_learning.device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
    set_seed,
)
from hf_learning.images import print_image_info, resize_keep_aspect, save_image
from hf_learning.utils import get_timestamp, print_header, save_log


def capture_frame(
    camera_id: int = 0,
) -> Image.Image:

    cap = cv2.VideoCapture(camera_id)

    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open camera: {camera_id}"
            )

        print(
            "\nカメラ映像を表示します。"
            "スペースキーで撮影、qで終了。"
        )

        captured_frame = None

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            cv2.imshow(
                "Webcam - Space: capture / q: quit",
                frame,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                captured_frame = frame
                break

            if key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if captured_frame is None:
        raise RuntimeError(
            "No frame captured."
        )

    rgb_frame = cv2.cvtColor(
        captured_frame,
        cv2.COLOR_BGR2RGB,
    )

    return Image.fromarray(rgb_frame)


def main():

    print_header("Webcam VLM")

    create_dirs()
    set_seed(SEED, deterministic_cudnn=True)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    processor, model = load_qwen_vl_model(
        device=device
    )

    logs = []

    while True:

        command = input(
            "\n撮影しますか？ "
            "(Enter: 撮影 / q: 終了): "
        ).strip()

        if command.lower() in [
            "q",
            "quit",
            "exit",
        ]:
            print("\n終了します。")
            break

        image = capture_frame(
            camera_id=0
        )

        print_header("Captured Image")
        print_image_info(image)

        image = resize_keep_aspect(
            image,
            MAX_IMAGE_SIZE,
        )

        print_header("Resized Image")
        print_image_info(image)

        image_path = (
            OUTPUT_DIR
            / f"webcam_{get_timestamp()}.jpg"
        )

        save_image(
            image,
            image_path,
        )

        question = input(
            "\n画像について質問してください: "
        ).strip()

        if not question:
            question = (
                "この画像に写っているものを"
                "日本語で簡潔に説明してください。"
            )

        answer = generate_answer(
            images=[image],
            question=question,
            processor=processor,
            model=model,
            device=device,
        )

        print_header("Answer")
        print(answer)

        logs.append(
            {
                "model": QWEN_VL_MODEL_NAME,
                "image": str(image_path),
                "question": question,
                "answer": answer,
            }
        )

        clear_cuda_cache()

    log_path = save_log(
        logs,
        OUTPUT_DIR,
        prefix="webcam_vlm",
    )

    print(f"\nSaved chat log: {log_path}")


if __name__ == "__main__":
    main()

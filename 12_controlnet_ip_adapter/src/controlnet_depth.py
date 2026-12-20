from config import (
    BASE_MODEL_NAME,
    CONTROLNET_DEPTH_MODEL,
    CUDA_ID,
    GUIDANCE_SCALE,
    HEIGHT,
    MAX_IMAGE_SIZE,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    PROMPT,
    SEED,
    WIDTH,
    create_dirs,
)

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
)

from controlnet_pipeline import generate_image, get_input_image_path, load_pipeline
from device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
)
from image_utils import (
    load_image,
    print_image_info,
    resize_keep_aspect,
    save_image,
)
from utils import (
    get_timestamp,
    print_header,
    save_generation_log,
    save_image_prompt,
    set_seed,
)

DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"


def create_depth_image(
    image: Image.Image,
) -> Image.Image:

    # Depth推定はCPUで固定する
    depth_device = torch.device("cpu")

    processor = AutoImageProcessor.from_pretrained(
        DEPTH_MODEL_NAME
    )

    model = AutoModelForDepthEstimation.from_pretrained(
        DEPTH_MODEL_NAME
    )

    model.to(depth_device)
    model.eval()

    inputs = processor(
        images=image,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(depth_device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    predicted_depth = outputs.predicted_depth

    prediction = F.interpolate(
        predicted_depth.unsqueeze(1),
        size=(HEIGHT, WIDTH),
        mode="bicubic",
        align_corners=False,
    )

    depth = prediction.squeeze().cpu().numpy()

    depth = depth - depth.min()
    if depth.max() > 0:
        depth = depth / depth.max() * 255.0

    depth = depth.astype("uint8")

    depth_image = Image.fromarray(depth)
    depth_image = depth_image.convert("RGB")

    return depth_image


def prepare_control_image():
    image_path = get_input_image_path()

    image = load_image(image_path)

    print_header("Original Image")
    print_image_info(image)

    image = resize_keep_aspect(
        image,
        MAX_IMAGE_SIZE,
    )

    image = image.resize(
        (WIDTH, HEIGHT)
    )

    print_header("Resized Image")
    print_image_info(image)

    depth_image = create_depth_image(image)

    print_header("Depth Image")
    print_image_info(depth_image)

    return image_path, image, depth_image


def main():
    print_header("ControlNet Depth")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    input_path, original_image, depth_image = prepare_control_image()

    timestamp = get_timestamp()

    depth_path = (
        OUTPUT_DIR
        / f"controlnet_depth_input_{timestamp}.png"
    )

    save_image(
        depth_image,
        depth_path,
    )

    pipe = load_pipeline(CONTROLNET_DEPTH_MODEL, device)

    generated_image = generate_image(
        pipe=pipe,
        control_image=depth_image,
        device=device,
        conditioning_scale=0.8,
    )

    output_path = (
        OUTPUT_DIR
        / f"controlnet_depth_{timestamp}.png"
    )

    save_image(
        generated_image,
        output_path,
    )

    save_image_prompt(
        output_path,
        PROMPT,
    )

    log_path = save_generation_log(
        {
            "script": "controlnet_depth.py",
            "base_model": BASE_MODEL_NAME,
            "controlnet_model": CONTROLNET_DEPTH_MODEL,
            "depth_model": DEPTH_MODEL_NAME,
            "input_image": str(input_path),
            "depth_image": str(depth_path),
            "output_image": str(output_path),
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE_PROMPT,
            "height": HEIGHT,
            "width": WIDTH,
            "num_inference_steps": NUM_INFERENCE_STEPS,
            "guidance_scale": GUIDANCE_SCALE,
            "controlnet_conditioning_scale": 0.8,
            "seed": SEED,
        }
    )

    print_header("Saved")
    print(f"Depth : {depth_path}")
    print(f"Image : {output_path}")
    print(f"Log   : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()

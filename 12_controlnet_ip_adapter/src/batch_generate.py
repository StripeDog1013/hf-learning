from config import (
    BASE_MODEL_NAME,
    CUDA_ID,
    GUIDANCE_SCALE,
    HEIGHT,
    NEGATIVE_PROMPT,
    NUM_INFERENCE_STEPS,
    OUTPUT_DIR,
    SEED,
    WIDTH,
    create_dirs,
)

from hf_learning.device import (
    clear_cuda_cache,
    get_torch_device,
    print_device_info,
    set_seed,
)
from hf_learning.images import save_image
from hf_learning.utils import get_timestamp, print_header, save_log
from sdxl_txt2img import generate_image, load_pipeline

PROMPTS = [
    "A cute Shiba Inu wearing a blue jacket, realistic, high quality",
    "A futuristic city at night, neon lights, cinematic, high detail",
    "A small robot reading a book in a cozy room, warm lighting",
    "A fantasy castle floating above clouds, epic, detailed",
    "A bowl of ramen on a wooden table, realistic food photography",
]


def main():

    print_header("Batch Generate SDXL")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(
        cuda_id=CUDA_ID
    )

    print_device_info(
        cuda_id=CUDA_ID
    )

    pipe = load_pipeline(
        device=device
    )

    logs = []

    batch_timestamp = get_timestamp()

    for i, prompt in enumerate(
        PROMPTS,
        start=1,
    ):

        seed = SEED + i

        print_header(
            f"Generate {i}/{len(PROMPTS)}"
        )

        print(prompt)

        image = generate_image(
            pipe=pipe,
            prompt=prompt,
            seed=seed,
            device=device,
        )

        output_path = (
            OUTPUT_DIR
            / f"batch_{batch_timestamp}_{i:03d}.png"
        )

        save_image(image, output_path, prompt=prompt)

        logs.append(
            {
                "index": i,
                "prompt": prompt,
                "negative_prompt": NEGATIVE_PROMPT,
                "height": HEIGHT,
                "width": WIDTH,
                "num_inference_steps": NUM_INFERENCE_STEPS,
                "guidance_scale": GUIDANCE_SCALE,
                "seed": seed,
                "output": str(output_path),
            }
        )

        print(f"Saved: {output_path}")

    log_path = save_log(
        {
            "script": "batch_generate.py",
            "base_model": BASE_MODEL_NAME,
            "batch_timestamp": batch_timestamp,
            "items": logs,
        },
        OUTPUT_DIR,
        prefix="generation_log",
    )

    print_header("Finished")
    print(f"Log: {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()

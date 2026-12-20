from config import (
    CUDA_ID,
    GENERATION_KWARGS,
    SEED,
    OUTPUT_DIR,
)

from diffusers import (
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    DPMSolverMultistepScheduler,
)

from hf_learning.device import create_generator, get_device, print_device_info
from hf_learning.diffusion import print_generation_settings
from hf_learning.images import save_image
from load_pipeline import load_text_to_image_pipeline

SCHEDULERS = {
    "euler": EulerDiscreteScheduler,
    "euler_a": EulerAncestralDiscreteScheduler,
    "dpm_solver": DPMSolverMultistepScheduler,
}


def set_scheduler(pipe, scheduler_class):
    pipe.scheduler = scheduler_class.from_config(
        pipe.scheduler.config,
    )

    return pipe


def generate_with_scheduler(
    pipe,
    scheduler_name: str,
    scheduler_class,
):
    device = get_device(cuda_id=CUDA_ID)

    pipe = set_scheduler(
        pipe,
        scheduler_class,
    )

    generator = create_generator(device, SEED)
    image = pipe(generator=generator, **GENERATION_KWARGS).images[0]

    output_path = save_image(image, OUTPUT_DIR / f"scheduler_{scheduler_name}.png")

    print(
        f"Saved {scheduler_name}: "
        f"{output_path}"
    )


def main():
    print_device_info(cuda_id=CUDA_ID)

    print_generation_settings(seed=SEED, **GENERATION_KWARGS)

    pipe = load_text_to_image_pipeline()

    for scheduler_name, scheduler_class in SCHEDULERS.items():
        print(f"\n=== Scheduler: {scheduler_name} ===")

        generate_with_scheduler(
            pipe=pipe,
            scheduler_name=scheduler_name,
            scheduler_class=scheduler_class,
        )

    print("\nScheduler comparison completed.")


if __name__ == "__main__":
    main()

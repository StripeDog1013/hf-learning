from config import (
    MODEL_NAME,
    CUDA_ID,
    DATA_DIR,
    IMAGE_SIZE,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    GRADIENT_ACCUMULATION_STEPS,
    MAX_GRAD_NORM,
    LORA_RANK,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_OUTPUT_DIR,
    LORA_WEIGHT_NAME,
    LOG_DIR,
    SEED,
)

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from peft import get_peft_model_state_dict
from diffusers import StableDiffusionPipeline
from tqdm import tqdm

from hf_learning.device import print_device_info
from hf_learning.diffusion import build_unet_lora_config
from hf_learning.utils import create_directories
from dataset import load_dataset
from load_pipeline import prepare_train_components


def print_train_settings(
    model_name: str,
    data_dir,
    image_size: int,
    batch_size: int,
    learning_rate: float,
    num_epochs: int,
    lora_rank: int,
    lora_alpha: int,
) -> None:
    print("\n=== Training Settings ===")
    print(f"Model Name     : {model_name}")
    print(f"Data Dir       : {data_dir}")
    print(f"Image Size     : {image_size}")
    print(f"Batch Size     : {batch_size}")
    print(f"Learning Rate  : {learning_rate}")
    print(f"Epochs         : {num_epochs}")
    print(f"LoRA Rank      : {lora_rank}")
    print(f"LoRA Alpha     : {lora_alpha}")


def collate_fn(batch):
    pixel_values = torch.stack(
        [
            item["pixel_values"]
            for item in batch
        ]
    )

    prompts = [
        item["prompt"]
        for item in batch
    ]

    return {
        "pixel_values": pixel_values,
        "prompts": prompts,
    }


def add_lora_to_unet(unet, *, resume: bool = False):
    if resume:
        if not LORA_OUTPUT_DIR.is_dir():
            raise FileNotFoundError(f"LoRA directory not found: {LORA_OUTPUT_DIR}")

        # 保存済みのアダプター自体を学習する。ベースモデルには結合しない。
        unet.load_lora_adapter(
            LORA_OUTPUT_DIR,
            weight_name=LORA_WEIGHT_NAME,
            prefix="unet",
            adapter_name="default",
            local_files_only=True,
        )
        return unet

    lora_config = build_unet_lora_config(LORA_RANK, LORA_ALPHA, LORA_DROPOUT)
    unet.add_adapter(lora_config)

    return unet


def get_lora_parameters(unet):
    params = []

    for name, param in unet.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = True
            params.append(param)
        else:
            param.requires_grad = False

    return params


def encode_prompts(
    tokenizer,
    text_encoder,
    prompts,
    device,
):
    text_inputs = tokenizer(
        prompts,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )

    input_ids = text_inputs.input_ids.to(device)

    with torch.no_grad():
        encoder_hidden_states = text_encoder(
            input_ids
        )[0]

    return encoder_hidden_states


def train_one_epoch(
    epoch,
    dataloader,
    components,
    optimizer,
    device,
):
    vae = components["vae"]
    text_encoder = components["text_encoder"]
    tokenizer = components["tokenizer"]
    unet = components["unet"]
    noise_scheduler = components["noise_scheduler"]

    total_loss = 0.0

    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}",
    )

    optimizer.zero_grad()

    for step, batch in enumerate(progress_bar):
        pixel_values = batch["pixel_values"].to(
            device=device,
            dtype=vae.dtype,
        )

        prompts = batch["prompts"]

        with torch.no_grad():
            latents = vae.encode(
                pixel_values
            ).latent_dist.sample()

            latents = latents * vae.config.scaling_factor

        noise = torch.randn_like(latents)

        batch_size = latents.shape[0]

        timesteps = torch.randint(
            0,
            noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=device,
        ).long()

        noisy_latents = noise_scheduler.add_noise(
            latents,
            noise,
            timesteps,
        )

        encoder_hidden_states = encode_prompts(
            tokenizer=tokenizer,
            text_encoder=text_encoder,
            prompts=prompts,
            device=device,
        )

        model_pred = unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states,
        ).sample

        loss = F.mse_loss(
            model_pred.float(),
            noise.float(),
            reduction="mean",
        )

        # 最後のグループはバッチ数が少ない場合がある。
        group_start = step - step % GRADIENT_ACCUMULATION_STEPS
        group_size = min(GRADIENT_ACCUMULATION_STEPS, len(dataloader) - group_start)
        (loss / group_size).backward()

        if (
            (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0
            or (step + 1) == len(dataloader)
        ):
            torch.nn.utils.clip_grad_norm_(
                get_lora_parameters(unet),
                MAX_GRAD_NORM,
            )

            optimizer.step()
            optimizer.zero_grad()

        loss_value = loss.item()
        total_loss += loss_value
        progress_bar.set_postfix({"loss": f"{loss_value:.6f}"})

    avg_loss = total_loss / len(dataloader)

    return avg_loss


def save_lora_weights(unet):
    create_directories(LORA_OUTPUT_DIR)

    unet_lora_state_dict = get_peft_model_state_dict(
        unet
    )

    StableDiffusionPipeline.save_lora_weights(
        save_directory=LORA_OUTPUT_DIR,
        weight_name=LORA_WEIGHT_NAME,
        unet_lora_layers=unet_lora_state_dict,
    )

    print(f"\nLoRA saved to: {LORA_OUTPUT_DIR}")


def main(*, resume: bool = False) -> None:
    torch.manual_seed(SEED)

    print_device_info(cuda_id=CUDA_ID)

    print_train_settings(
        model_name=MODEL_NAME,
        data_dir=DATA_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        num_epochs=NUM_EPOCHS,
        lora_rank=LORA_RANK,
        lora_alpha=LORA_ALPHA,
    )

    create_directories(LOG_DIR)

    dataset = load_dataset()

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    components = prepare_train_components()
    device = components["device"]

    unet = add_lora_to_unet(components["unet"], resume=resume)

    lora_params = get_lora_parameters(unet)

    print("\n=== LoRA Parameters ===")
    print(
        f"Trainable LoRA params: "
        f"{sum(p.numel() for p in lora_params):,}"
    )

    optimizer = torch.optim.AdamW(
        lora_params,
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    for epoch in range(NUM_EPOCHS):
        avg_loss = train_one_epoch(
            epoch=epoch,
            dataloader=dataloader,
            components=components,
            optimizer=optimizer,
            device=device,
        )

        print(
            f"Epoch {epoch + 1}/{NUM_EPOCHS} "
            f"Average Loss: {avg_loss:.6f}"
        )

    save_lora_weights(unet)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()

import os
from pathlib import Path

from config import (
    CUDA_ID,
    DATASET_DIR,
    GRADIENT_ACCUMULATION_STEPS,
    TRAIN_HEIGHT,
    TRAIN_WIDTH,
    LEARNING_RATE,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_RANK,
    MAX_GRAD_NORM,
    NUM_EPOCHS,
    PHYSICAL_CUDA_ID,
    SAVE_STEPS,
    SDXL_BASE_MODEL_NAME,
    SDXL_LORA_DIR,
    SEED,
    TRAIN_BATCH_SIZE,
    USE_CUDA_VISIBLE_DEVICES,
    
    create_dirs,
)

if USE_CUDA_VISIBLE_DEVICES:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_CUDA_ID)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, StableDiffusionXLPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from device import clear_cuda_cache, get_torch_device, print_device_info
from utils import load_json, print_header, save_training_log, set_seed


class ImageCaptionDataset(Dataset):
    def __init__(self, json_path: Path):
        self.items = load_json(json_path)

        self.transform = transforms.Compose(
            [
                transforms.Resize(
                    (TRAIN_HEIGHT, TRAIN_WIDTH),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
                transforms.CenterCrop((TRAIN_HEIGHT, TRAIN_WIDTH)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]

        image = Image.open(item["image"]).convert("RGB")
        pixel_values = self.transform(image)

        return {
            "pixel_values": pixel_values,
            "caption": item["caption"],
        }


def collate_fn(batch):
    return {
        "pixel_values": torch.stack(
            [item["pixel_values"] for item in batch]
        ),
        "captions": [
            item["caption"] for item in batch
        ],
    }


def load_pipeline(device: torch.device):
    # NaN対策のため、学習時はfp32固定
    dtype = torch.float32

    pipe = StableDiffusionXLPipeline.from_pretrained(
        SDXL_BASE_MODEL_NAME,
        torch_dtype=dtype,
        use_safetensors=True,
    )

    pipe.to(device)

    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder_2.requires_grad_(False)

    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.text_encoder_2.eval()

    pipe.unet.to(device)
    pipe.vae.to(device)
    pipe.text_encoder.to(device)
    pipe.text_encoder_2.to(device)

    return pipe


def add_lora_to_unet(unet):
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        init_lora_weights="gaussian",
        target_modules=[
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
        ],
    )

    unet.add_adapter(lora_config)

    # UNet本体は凍結、LoRA層だけ学習
    for name, param in unet.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    return unet


def get_trainable_params(model):
    return [
        p for p in model.parameters()
        if p.requires_grad
    ]


def print_trainable_params(model):
    trainable = 0
    total = 0

    for param in model.parameters():
        count = param.numel()
        total += count

        if param.requires_grad:
            trainable += count

    print_header("Trainable Parameters")
    print(f"trainable: {trainable:,}")
    print(f"total    : {total:,}")
    print(f"ratio    : {trainable / total * 100:.4f}%")


def get_add_time_ids(
    batch_size: int,
    device: torch.device,
    dtype,
):
    add_time_ids = torch.tensor(
        [[TRAIN_HEIGHT, TRAIN_WIDTH, 0, 0, TRAIN_HEIGHT, TRAIN_WIDTH]],
        dtype=dtype,
        device=device,
    )

    return add_time_ids.repeat(batch_size, 1)


@torch.no_grad()
def encode_prompts(pipe, captions, device):
    (
        prompt_embeds,
        _,
        pooled_prompt_embeds,
        _,
    ) = pipe.encode_prompt(
        prompt=captions,
        device=device,
        num_images_per_prompt=1,
        do_classifier_free_guidance=False,
    )

    return (
        prompt_embeds.float(),
        pooled_prompt_embeds.float(),
    )


def train_one_epoch(
    epoch,
    dataloader,
    pipe,
    noise_scheduler,
    optimizer,
    device,
):
    pipe.unet.train()

    total_loss = 0.0
    
    progress_bar = tqdm(
        dataloader,
        desc=f"Epoch {epoch + 1}",
    )
    
    optimizer.zero_grad()

    for step, batch in enumerate(progress_bar):
        pixel_values = batch["pixel_values"].to(
            device=device,
            dtype=torch.float32,
        )

        captions = batch["captions"]

        with torch.no_grad():
            latents = pipe.vae.encode(
                pixel_values
            ).latent_dist.sample()

            latents = latents * pipe.vae.config.scaling_factor
            latents = latents.float()

            prompt_embeds, pooled_prompt_embeds = encode_prompts(
                pipe=pipe,
                captions=captions,
                device=device,
            )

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

        add_time_ids = get_add_time_ids(
            batch_size=batch_size,
            device=device,
            dtype=prompt_embeds.dtype,
        )

        added_cond_kwargs = {
            "text_embeds": pooled_prompt_embeds,
            "time_ids": add_time_ids,
        }

        model_pred = pipe.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs=added_cond_kwargs,
        ).sample

        loss = F.mse_loss(
            model_pred.float(),
            noise.float(),
            reduction="mean",
        )

        if torch.isnan(loss):
            raise RuntimeError(
                "Loss became NaN. "
                "Try lowering LEARNING_RATE or using smaller image size."
            )

        loss = loss / GRADIENT_ACCUMULATION_STEPS
        loss.backward()

        if step % GRADIENT_ACCUMULATION_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(
                get_trainable_params(pipe.unet),
                MAX_GRAD_NORM,
            )

            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

        progress_bar.set_postfix(
            {
                "loss": f"{loss.item() * GRADIENT_ACCUMULATION_STEPS:.6f}"
            }
        )
        
        # if step % 10 == 0:
        #     print(
        #         f"epoch={epoch} "
        #         f"step={step} "
        #         f"loss={loss.item() * GRADIENT_ACCUMULATION_STEPS:.6f}"
        #     )

    return total_loss / len(dataloader)


def save_lora_weights(pipe, output_dir: Path):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    unet_lora_state_dict = convert_state_dict_to_diffusers(
        get_peft_model_state_dict(pipe.unet)
    )

    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=output_dir,
        unet_lora_layers=unet_lora_state_dict,
    )


def main():
    print_header("Train SDXL LoRA")

    create_dirs()
    set_seed(SEED)

    device = get_torch_device(cuda_id=CUDA_ID)
    print_device_info(cuda_id=CUDA_ID)

    train_json = DATASET_DIR / "train.json"

    if not train_json.exists():
        raise FileNotFoundError(
            f"{train_json} not found. Run dataset_utils.py first."
        )

    dataset = ImageCaptionDataset(train_json)

    if len(dataset) == 0:
        raise RuntimeError("Training dataset is empty.")

    dataloader = DataLoader(
        dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
    )

    pipe = load_pipeline(device=device)

    pipe.unet = add_lora_to_unet(pipe.unet)
    print_trainable_params(pipe.unet)

    optimizer = torch.optim.AdamW(
        get_trainable_params(pipe.unet),
        lr=LEARNING_RATE,
    )

    noise_scheduler = DDPMScheduler.from_config(
        pipe.scheduler.config
    )

    losses = []
    global_step = 0

    for epoch in range(NUM_EPOCHS):
        avg_loss = train_one_epoch(
            epoch=epoch,
            dataloader=dataloader,
            pipe=pipe,
            noise_scheduler=noise_scheduler,
            optimizer=optimizer,
            device=device,
        )

        losses.append(
            {
                "epoch": epoch,
                "loss": avg_loss,
            }
        )

        print(
            f"Epoch {epoch + 1} finished. "
            f"avg_loss={avg_loss:.6f}"
        )

        global_step += len(dataloader)

        if SAVE_STEPS > 0 and global_step % SAVE_STEPS == 0:
            save_lora_weights(
                pipe=pipe,
                output_dir=SDXL_LORA_DIR / f"step_{global_step}",
            )

    save_lora_weights(
        pipe=pipe,
        output_dir=SDXL_LORA_DIR,
    )

    log_path = save_training_log(
        {
            "script": "train_sdxl_lora.py",
            "base_model": SDXL_BASE_MODEL_NAME,
            "lora_dir": str(SDXL_LORA_DIR),
            "train_json": str(train_json),
            "num_items": len(dataset),
            "epochs": NUM_EPOCHS,
            "batch_size": TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "learning_rate": LEARNING_RATE,
            "lora_rank": LORA_RANK,
            "lora_alpha": LORA_ALPHA,
            "losses": losses,
        },
        SDXL_LORA_DIR,
    )

    print_header("Saved")
    print(f"LoRA: {SDXL_LORA_DIR}")
    print(f"Log : {log_path}")

    clear_cuda_cache()


if __name__ == "__main__":
    main()
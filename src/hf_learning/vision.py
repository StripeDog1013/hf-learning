"""ViT・SegFormer・DETR の学習とチェックポイントの復元。"""

from typing import Literal

from transformers import AutoImageProcessor, Trainer

from .device import get_device

TrainMode = Literal["train", "resume", "continue"]


def select_split(datasets, split: str):
    train, valid = datasets
    if split == "train":
        return train
    if split == "validation":
        return valid
    raise ValueError("TARGET_SPLIT must be 'train' or 'validation'")


def load_image_processor(model_name_or_path: str):
    print(f"Loading image processor: {model_name_or_path}")
    return AutoImageProcessor.from_pretrained(model_name_or_path)


def load_vision_model(
    model_class, model_path: str, cuda_id: int, *, training: bool = False, **kwargs
):
    device = get_device(cuda_id)
    print(f"Loading model: {model_path}")
    model = model_class.from_pretrained(model_path, **kwargs)
    model.to(device)
    if training:
        model.train()
    else:
        model.eval()
    return model


def train_and_save(trainer: Trainer, image_processor, mode: TrainMode) -> None:
    """resume は学習状態を復元し、continue は追加学習の結果を別名で保存する。"""
    trainer.train(resume_from_checkpoint=mode == "resume")
    name = "continued_model" if mode == "continue" else "final_model"
    output_dir = f"{trainer.args.output_dir}/{name}"
    trainer.save_model(output_dir)
    image_processor.save_pretrained(output_dir)
    print("\nTraining completed.")
    print(f"Model saved to: {output_dir}")


class VisionTrainer(Trainer):
    # Transformers 5 は保存時に元の配布形式へ重みの名前を戻す。
    # Trainer が PyTorch で直接読むと変換されないため、モデルの読込処理を使う。
    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        if self.is_fsdp_enabled or self.is_deepspeed_enabled:
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        target = self.model if model is None else model
        restored, info = type(target).from_pretrained(
            resume_from_checkpoint, local_files_only=True, output_loading_info=True
        )
        if info["missing_keys"] or info["unexpected_keys"]:
            raise ValueError(
                f"Checkpoint weights do not match {resume_from_checkpoint}: {info}"
            )
        target.load_state_dict(restored.state_dict(), strict=True)

    def _load_best_model(self):
        if self.is_fsdp_enabled or self.is_deepspeed_enabled:
            return super()._load_best_model()
        self._load_from_checkpoint(self.state.best_model_checkpoint)

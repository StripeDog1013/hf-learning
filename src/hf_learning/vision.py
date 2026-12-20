"""ViT・SegFormer・DETR のチェックポイントを復元する Trainer。"""

from transformers import Trainer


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

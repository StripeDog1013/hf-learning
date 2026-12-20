"""外部モデルを取得せず、Trainer が保存した重みを全層で照合する。"""

import tempfile
import unittest
from unittest.mock import Mock

import torch
from transformers import (
    DetrConfig,
    DetrForObjectDetection,
    ResNetConfig,
    SegformerConfig,
    SegformerForSemanticSegmentation,
    TrainingArguments,
    ViTConfig,
    ViTForImageClassification,
)

from hf_learning.vision import VisionTrainer, select_split, train_and_save


class VisionCheckpointTest(unittest.TestCase):
    def test_select_split(self):
        datasets = ["train data", "valid data"]
        self.assertEqual(select_split(datasets, "train"), datasets[0])
        self.assertEqual(select_split(datasets, "validation"), datasets[1])
        with self.assertRaises(ValueError):
            select_split(datasets, "test")

    def test_train_modes(self):
        for mode, resume, name in [
            ("train", False, "final_model"),
            ("resume", True, "final_model"),
            ("continue", False, "continued_model"),
        ]:
            with self.subTest(mode=mode):
                trainer, processor = Mock(), Mock()
                trainer.args.output_dir = "checkpoints"
                train_and_save(trainer, processor, mode)
                trainer.train.assert_called_once_with(resume_from_checkpoint=resume)
                trainer.save_model.assert_called_once_with(f"checkpoints/{name}")
                processor.save_pretrained.assert_called_once_with(f"checkpoints/{name}")

    def check_round_trip(self, model):
        with tempfile.TemporaryDirectory() as directory:
            trainer = VisionTrainer(
                model=model,
                args=TrainingArguments(
                    output_dir=directory, use_cpu=True, report_to="none"
                ),
            )
            trainer.save_model(directory)
            expected = {k: v.clone() for k, v in model.state_dict().items()}
            trainer.state.best_model_checkpoint = directory

            for mode in ("resume", "best"):
                with self.subTest(mode=mode), torch.no_grad():
                    for parameter in model.parameters():
                        parameter.add_(1)
                    if mode == "resume":
                        trainer._load_from_checkpoint(directory)
                    else:
                        trainer._load_best_model()
                    torch.testing.assert_close(
                        model.state_dict(), expected, rtol=0, atol=0
                    )

    def test_vit(self):
        config = ViTConfig(
            image_size=32,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
        )
        self.check_round_trip(ViTForImageClassification(config))

    def test_segformer(self):
        config = SegformerConfig(
            hidden_sizes=[8, 16, 32, 64],
            depths=[1, 1, 1, 1],
            num_attention_heads=[1, 2, 4, 8],
            decoder_hidden_size=16,
        )
        self.check_round_trip(SegformerForSemanticSegmentation(config))

    def test_detr(self):
        backbone = ResNetConfig(
            embedding_size=8,
            hidden_sizes=[8, 16, 32, 64],
            depths=[1, 1, 1, 1],
            out_features=["stage4"],
        )
        config = DetrConfig(
            backbone_config=backbone,
            use_timm_backbone=False,
            use_pretrained_backbone=False,
            num_queries=5,
            encoder_layers=1,
            decoder_layers=1,
            d_model=32,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=64,
            decoder_ffn_dim=64,
        )
        self.check_round_trip(DetrForObjectDetection(config))

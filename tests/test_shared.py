"""実機の GPU や Hub のモデルがなくても試せる共通処理のテスト。"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from hf_learning import device, diffusion, images, instruction, llm, training, utils


class DeviceTest(unittest.TestCase):
    @patch("torch.cuda.is_available", return_value=True)
    @patch("torch.cuda.device_count", return_value=2)
    def test_cuda_id(self, count, available):
        self.assertEqual(device.get_device(), "cuda:0")
        self.assertEqual(device.get_torch_device(1), torch.device("cuda:1"))
        for invalid in (-1, 2):
            with self.subTest(cuda_id=invalid), self.assertRaises(ValueError):
                device.get_device(invalid)

    @patch("torch.cuda.is_available", return_value=False)
    def test_fallback(self, available):
        for has_mps, expected in [(True, "mps"), (False, "cpu")]:
            with (
                self.subTest(device=expected),
                patch("torch.backends.mps.is_available", return_value=has_mps),
            ):
                self.assertEqual(device.get_device(), expected)
                self.assertEqual(device.get_torch_device().type, expected)
        with patch("torch.cuda.empty_cache") as clear:
            device.clear_cuda_cache()
            clear.assert_not_called()

    def test_diffusion_precision_and_generator(self):
        self.assertIs(device.get_torch_dtype("cpu"), torch.float32)
        for name in ("mps", "cuda:1"):
            self.assertIs(device.get_torch_dtype(name), torch.float16)
        cpu = device.create_generator("cpu", 42)
        mps = device.create_generator("mps", 42)
        self.assertEqual(mps.device.type, "cpu")
        torch.testing.assert_close(
            torch.rand(3, generator=cpu), torch.rand(3, generator=mps)
        )

    def test_sync_selected_gpu(self):
        with patch("torch.cuda.synchronize") as sync:
            device.sync_device("cpu")
            sync.assert_not_called()
            device.sync_device("cuda:1")
            sync.assert_called_once_with(torch.device("cuda:1"))

    def test_determinism_is_opt_in(self):
        with patch("torch.backends.cudnn") as cudnn, patch("torch.manual_seed"):
            cudnn.deterministic, cudnn.benchmark = False, True
            device.set_seed(42)
            self.assertFalse(cudnn.deterministic)
            self.assertTrue(cudnn.benchmark)
            device.set_seed(42, deterministic_cudnn=True)
            self.assertTrue(cudnn.deterministic)
            self.assertFalse(cudnn.benchmark)


class DiffusionTest(unittest.TestCase):
    def test_sdxl_weights(self):
        for name, use_variant, variant, dtype in [
            ("cpu", True, None, torch.float32),
            ("mps", True, None, torch.float32),
            ("cuda:1", True, "fp16", torch.float16),
            ("cuda:1", False, None, torch.float16),
        ]:
            with self.subTest(device=name, use_variant=use_variant):
                factory = Mock()
                target = torch.device(name)
                pipe = diffusion.load_sdxl_pipeline(
                    factory, "sdxl", target, use_fp16_variant=use_variant
                )
                factory.from_pretrained.assert_called_once_with(
                    "sdxl", torch_dtype=dtype, variant=variant, use_safetensors=True
                )
                pipe.to.assert_called_once_with(target)

    def test_benchmark_seeds_and_output(self):
        pipe = Mock()
        pipe.return_value.images = [Image.new("RGB", (2, 2))]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "outputs" / "last.png"
            result = diffusion.benchmark_pipeline(
                "base",
                pipe,
                "cpu",
                seed=12,
                output_path=path,
                generation_kwargs={"prompt": "猫"},
                num_runs=2,
                warmup_runs=1,
            )
            self.assertTrue(path.is_file())
            self.assertEqual(result["name"], "base")
            seeds = [
                call.kwargs["generator"].initial_seed() for call in pipe.call_args_list
            ]
            self.assertEqual(seeds, [12, 12, 13])


class TrainingTest(unittest.TestCase):
    def test_trainable_parameter_count(self):
        model = torch.nn.Linear(3, 2)
        model.bias.requires_grad_(False)
        self.assertEqual(training.count_trainable_parameters(model), (6, 8))
        self.assertEqual(
            training.count_trainable_parameters(torch.nn.Identity()), (0, 0)
        )

    def test_instruction_matches_inference_prompt(self):
        tokenizer = Mock(return_value={"input_ids": [1, 2, 3]})
        example = {"instruction": "挨拶して", "response": "こんにちは"}
        tokens = instruction.tokenize_example(example, tokenizer, max_length=17)
        prompt = "### Instruction:\n挨拶して\n\n### Response:\n"
        self.assertEqual(instruction.build_prompt("挨拶して"), prompt)
        tokenizer.assert_called_once_with(
            prompt + "こんにちは", max_length=17, truncation=True, padding="max_length"
        )
        self.assertEqual(tokens["labels"], tokens["input_ids"])
        self.assertIsNot(tokens["labels"], tokens["input_ids"])

    def test_completion_excludes_prompt(self):
        tokenizer = Mock(return_value={"input_ids": torch.tensor([[1, 2]])})
        tokenizer.eos_token_id = 7
        tokenizer.decode.return_value = "回答"
        model = Mock()
        model.generate.return_value = torch.tensor([[1, 2, 3, 4]])
        text = llm.generate_completion("質問", tokenizer, model, "cpu", do_sample=False)
        self.assertEqual(text, "回答")
        self.assertEqual(tokenizer.decode.call_args.args[0].tolist(), [3, 4])
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(model.generate.call_args.kwargs["pad_token_id"], 7)


class OutputTest(unittest.TestCase):
    def test_log_output_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("chat", "generation_log", "training_log"):
                directory = Path(tmp) / name
                data = {"出力": name}
                log = utils.save_log(data, directory, prefix=name)
                self.assertEqual(log.parent, directory)
                self.assertRegex(log.name, rf"^{name}_\d{{8}}_\d{{6}}\.json$")
                self.assertIn("出力", log.read_text(encoding="utf-8"))
                self.assertEqual(utils.load_json(log), data)

    def test_image_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "images"
            image = Image.new("L", (8, 4))
            path = images.save_image(image, directory / "base_1.png", prompt="猫")
            self.assertEqual(utils.load_text(path.with_suffix(".txt")), "猫")
            self.assertEqual(images.list_image_files(directory, (".png",)), [path])
            loaded = images.load_image(path)
            self.assertEqual(loaded.mode, "RGB")
            self.assertEqual(images.resize_keep_aspect(loaded, 4).size, (4, 2))
            self.assertEqual(loaded.size, (8, 4))
            targets = [("Base", "base_"), ("LoRA", "lora_")]
            grid = images.make_comparison_grid(directory, targets, (8, 8))
            self.assertEqual(grid.size, (8, 48))

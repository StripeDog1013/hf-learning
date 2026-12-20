import config

from hf_learning import instruction, training
from hf_learning.device import print_device_info
from load_model import load_lora_model
from lora_config import print_lora_status


def build_eval_args():
    return training.build_eval_args(config)


def main() -> None:
    print_device_info(config.CUDA_ID)
    tokenizer, model = load_lora_model()
    training.print_model_info(model)
    print_lora_status(model)

    trainer = instruction.build_trainer(
        model,
        tokenizer,
        build_eval_args(),
        valid_file=config.VALID_FILE,
        max_length=config.MAX_LENGTH,
    )
    instruction.print_eval_results(trainer.evaluate(), title="LoRA Evaluation Result")


if __name__ == "__main__":
    main()

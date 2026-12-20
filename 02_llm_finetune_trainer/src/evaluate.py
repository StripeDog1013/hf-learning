import config

from hf_learning import instruction, training
from hf_learning.device import print_device_info
from load_model import load_finetuned_model


def build_eval_args():
    return training.build_eval_args(config)


def main() -> None:
    print_device_info(config.CUDA_ID)
    tokenizer, model = load_finetuned_model()

    trainer = instruction.build_trainer(
        model,
        tokenizer,
        build_eval_args(),
        valid_file=config.VALID_FILE,
        max_length=config.MAX_LENGTH,
    )
    instruction.print_eval_results(trainer.evaluate())


if __name__ == "__main__":
    main()

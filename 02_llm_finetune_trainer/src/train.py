import config

from transformers import set_seed

from hf_learning import instruction, training
from hf_learning.device import print_device_info
from load_model import load_llm


def build_training_args():
    return training.build_training_args(config)


def main(*, resume_from_checkpoint: bool = False) -> None:
    set_seed(config.SEED)
    print_device_info(config.CUDA_ID)

    tokenizer, model = load_llm()

    trainer = instruction.build_trainer(
        model,
        tokenizer,
        build_training_args(),
        train_file=config.TRAIN_FILE,
        valid_file=config.VALID_FILE,
        max_length=config.MAX_LENGTH,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    final_dir = f"{config.OUTPUT_DIR}/final_model"
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    print("\nTraining completed.")
    print(f"Final model saved to: {final_dir}")


if __name__ == "__main__":
    main()

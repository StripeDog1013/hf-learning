import config

from peft import get_peft_model
from transformers import set_seed

from hf_learning import instruction, training
from hf_learning.device import print_device_info
from load_model import load_llm
from lora_config import build_lora_config, print_lora_config, print_lora_status


def build_training_args():
    return training.build_training_args(config)


def main(*, resume_from_checkpoint: bool = False) -> None:
    set_seed(config.SEED)
    print_device_info(config.CUDA_ID)

    tokenizer, base_model = load_llm()

    print("\n=== Before LoRA ===")
    training.print_model_info(base_model)
    print_lora_status(base_model)

    lora_config = build_lora_config()
    print_lora_config(lora_config)

    model = get_peft_model(
        base_model,
        lora_config,
    )

    print("\n=== After LoRA ===")
    training.print_model_info(model)
    print_lora_status(model)
    model.print_trainable_parameters()

    trainer = instruction.build_trainer(
        model,
        tokenizer,
        build_training_args(),
        train_file=config.TRAIN_FILE,
        valid_file=config.VALID_FILE,
        max_length=config.MAX_LENGTH,
    )
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    final_lora_dir = f"{config.OUTPUT_DIR}/final_lora"

    model.save_pretrained(final_lora_dir)
    tokenizer.save_pretrained(final_lora_dir)

    print("\nLoRA training completed.")
    print(f"Final LoRA adapter saved to: {final_lora_dir}")


if __name__ == "__main__":
    main()

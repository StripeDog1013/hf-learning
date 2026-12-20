"""保存済みの LoRA の重みから追加学習する。"""

from train_lora import main as train


if __name__ == "__main__":
    train(resume=True)

"""最新のチェックポイントから Trainer の学習状態を復元する。"""

from train_lora import main as train


if __name__ == "__main__":
    train(resume_from_checkpoint=True)

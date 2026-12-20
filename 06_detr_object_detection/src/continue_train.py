"""保存済みの final_model から新しい学習を開始する。"""

from train import main as train


if __name__ == "__main__":
    train(mode="continue")

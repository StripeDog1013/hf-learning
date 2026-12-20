"""学習用と検証用の JSONL の内容を確認する。"""

from config import TRAIN_FILE, VALID_FILE
from hf_learning.instruction import load_json_dataset
from hf_learning.training import print_dataset_info


if __name__ == "__main__":
    print_dataset_info(load_json_dataset(TRAIN_FILE), "Train Dataset")
    print_dataset_info(load_json_dataset(VALID_FILE), "Validation Dataset")

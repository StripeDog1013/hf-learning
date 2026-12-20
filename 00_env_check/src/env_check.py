"""モデルをダウンロードせずに実行環境を確認する。"""

import accelerate
import datasets
import peft
import torchvision

import check_diffusers
import check_python
import check_torch
import check_transformers


def main() -> None:
    check_python.main()
    check_torch.main()
    check_transformers.main()
    check_diffusers.main()

    for package in (torchvision, datasets, accelerate, peft):
        print(f"{package.__name__} {package.__version__}")


if __name__ == "__main__":
    main()

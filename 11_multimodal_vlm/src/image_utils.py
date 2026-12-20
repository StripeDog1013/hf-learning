"""サンプル画像の情報を表示する。"""

from config import DEFAULT_IMAGE
from hf_learning.images import load_image, print_image_info


if __name__ == "__main__":
    image = load_image(DEFAULT_IMAGE)
    print_image_info(image)
    image.show()

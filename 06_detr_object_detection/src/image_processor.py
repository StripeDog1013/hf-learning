import torch

from transformers import AutoImageProcessor

from config import MODEL_NAME


def load_image_processor(model_name_or_path: str = MODEL_NAME):
    print(f"Loading image processor: {model_name_or_path}")

    return AutoImageProcessor.from_pretrained(
        model_name_or_path,
    )


def convert_objects_to_annotations(example):
    objects = example["objects"]

    annotations = []

    for bbox, category, area in zip(
        objects["bbox"],
        objects["category"],
        objects["area"],
    ):
        annotations.append(
            {
                "bbox": bbox,
                "category_id": category,
                "area": area,
                "iscrowd": 0,
            }
        )

    return {
        "image_id": example["image_id"],
        "annotations": annotations,
    }


def transform_example(example, image_processor):
    image = example["image"].convert("RGB")

    target = convert_objects_to_annotations(
        example,
    )

    encoding = image_processor(
        images=image,
        annotations=target,
        return_tensors="pt",
    )

    return {
        "pixel_values": encoding["pixel_values"][0],
        "labels": encoding["labels"][0],
    }


def collate_fn(batch):
    """バッチ内の最大サイズに合わせ、画像部分だけが 1 のマスクを作る。"""
    images = [item["pixel_values"] for item in batch]
    height = max(image.shape[1] for image in images)
    width = max(image.shape[2] for image in images)

    pixels = images[0].new_zeros((len(batch), images[0].shape[0], height, width))
    masks = images[0].new_zeros((len(batch), height, width), dtype=torch.long)
    for index, image in enumerate(images):
        h, w = image.shape[1:]
        pixels[index, :, :h, :w] = image
        masks[index, :h, :w] = 1

    return {
        "pixel_values": pixels,
        "pixel_mask": masks,
        "labels": [item["labels"] for item in batch],
    }


class ObjectDetectionDataset:
    def __init__(self, dataset, image_processor):
        self.dataset = dataset
        self.image_processor = image_processor

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index: int):
        example = self.dataset[index]

        return transform_example(
            example,
            self.image_processor,
        )


def transform_dataset(dataset, image_processor):
    return ObjectDetectionDataset(
        dataset,
        image_processor,
    )


def print_processed_sample(dataset, index: int = 0):
    sample = dataset[index]

    print("\n=== Processed Sample ===")
    print(f"Keys               : {sample.keys()}")
    print(f"pixel_values shape : {sample['pixel_values'].shape}")
    print(f"labels keys        : {sample['labels'].keys()}")

    for key, value in sample["labels"].items():
        if hasattr(value, "shape"):
            print(f"{key:15}: {value.shape}")
        else:
            print(f"{key:15}: {value}")


def main():
    from dataset import load_datasets

    image_processor = load_image_processor()

    train_dataset, _ = load_datasets()

    processed_dataset = transform_dataset(
        train_dataset,
        image_processor,
    )

    print_processed_sample(
        processed_dataset,
    )


if __name__ == "__main__":
    main()

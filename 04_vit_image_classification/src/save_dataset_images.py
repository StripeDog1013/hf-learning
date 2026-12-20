from datasets import load_dataset

from config import DATASET_NAME, LOCAL_IMAGE_DATA_DIR
from dataset import get_label_column_name, get_label_names


def save_split(dataset, split_name: str) -> None:
    label_column = get_label_column_name(dataset)
    label_names = get_label_names(dataset)

    for index, sample in enumerate(dataset):
        label_name = label_names[sample[label_column]]
        output_dir = LOCAL_IMAGE_DATA_DIR / split_name / label_name
        output_dir.mkdir(parents=True, exist_ok=True)
        sample["image"].convert("RGB").save(output_dir / f"{index:05d}.jpg")


def main() -> None:
    dataset = load_dataset(DATASET_NAME)
    for split in ("train", "validation"):
        save_split(dataset[split], split)


if __name__ == "__main__":
    main()

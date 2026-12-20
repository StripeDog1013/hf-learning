from transformers import ViTForImageClassification

from config import MODEL_NAME
from dataset import get_label_names
from hf_learning.vision import load_vision_model


def build_label_mappings(train_dataset):
    label_names = get_label_names(train_dataset)

    id2label = {
        idx: label
        for idx, label in enumerate(label_names)
    }

    label2id = {
        label: idx
        for idx, label in id2label.items()
    }

    return id2label, label2id


def load_model(train_dataset, cuda_id: int = 0):
    id2label, label2id = build_label_mappings(train_dataset)
    print(f"Number of labels: {len(id2label)}")
    return load_vision_model(
        ViTForImageClassification,
        MODEL_NAME,
        cuda_id,
        training=True,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )


def load_model_for_inference(model_path: str, cuda_id: int = 0):
    return load_vision_model(ViTForImageClassification, model_path, cuda_id)

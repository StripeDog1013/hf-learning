from transformers import DetrForObjectDetection

from config import (
    MODEL_NAME,
    NUM_LABELS,
)

from hf_learning.vision import load_vision_model


ID2LABEL = {
    0: "coverall",
    1: "face_shield",
    2: "gloves",
    3: "goggles",
    4: "mask",
}

LABEL2ID = {
    label: idx
    for idx, label in ID2LABEL.items()
}


def load_model(cuda_id: int = 0):
    return load_vision_model(
        DetrForObjectDetection,
        MODEL_NAME,
        cuda_id,
        training=True,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )


def load_model_for_inference(model_path: str, cuda_id: int = 0):
    return load_vision_model(DetrForObjectDetection, model_path, cuda_id)

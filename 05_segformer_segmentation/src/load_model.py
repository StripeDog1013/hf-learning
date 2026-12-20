from transformers import SegformerForSemanticSegmentation

from config import MODEL_NAME
from hf_learning.vision import load_vision_model


def load_model(cuda_id: int = 0):
    return load_vision_model(
        SegformerForSemanticSegmentation, MODEL_NAME, cuda_id, training=True
    )


def load_model_for_inference(model_path: str, cuda_id: int = 0):
    return load_vision_model(SegformerForSemanticSegmentation, model_path, cuda_id)

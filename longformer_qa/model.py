"""Nạp tokenizer và model hỏi đáp."""
from transformers import AutoTokenizer, LongformerForQuestionAnswering

from longformer_qa.config import MODEL_NAME, device


def load_model(model_name=MODEL_NAME):
    """Nạp tokenizer và model hỏi đáp, đưa lên thiết bị, bật chế độ dùng (eval)."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = LongformerForQuestionAnswering.from_pretrained(model_name).to(device).eval()
    if device.type == "cuda":
        model = model.half()  # T4: fp16 cho nhanh và nhẹ
    return tokenizer, model

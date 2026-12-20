"""Nạp tokenizer và model hỏi đáp."""
from transformers import AutoTokenizer, LongformerForQuestionAnswering

from longformer_qa.config import MODEL_NAME, device


DOWNLOAD_HINT = (
    "Không tải được model '{model_name}'. Lỗi 403 thường do mạng (VPN, proxy công ty) chặn tên miền tải "
    "trọng số của Hugging Face. Cách xử lý: (1) tắt VPN hoặc đổi mạng; (2) chạy trên Google Colab; "
    "(3) tải model ở máy khác rồi đặt biến môi trường LONGFORMER_MODEL trỏ tới thư mục đó. Xem mục "
    "'Xử lý lỗi thường gặp' trong README."
)


def load_model(model_name=MODEL_NAME):
    """Nạp tokenizer và model hỏi đáp, đưa lên thiết bị, bật chế độ dùng (eval)."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = LongformerForQuestionAnswering.from_pretrained(model_name).to(device).eval()
    except (OSError, RuntimeError) as error:
        raise RuntimeError(DOWNLOAD_HINT.format(model_name=model_name)) from error
    if device.type == "cuda":
        model = model.half()  # T4: fp16 cho nhanh và nhẹ
    return tokenizer, model

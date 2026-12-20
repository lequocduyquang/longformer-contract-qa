"""Nạp tokenizer và model hỏi đáp."""
import pickle

from transformers import AutoTokenizer, LongformerForQuestionAnswering

from longformer_qa.config import MODEL_NAME, device


DOWNLOAD_HINT = (
    "Không tải được model '{model_name}'. Lỗi 403 thường do mạng (VPN, proxy công ty) chặn tên miền tải "
    "trọng số của Hugging Face. Cách xử lý: (1) tắt VPN hoặc đổi mạng; (2) chạy trên Google Colab; "
    "(3) tải model ở máy khác rồi đặt biến môi trường LONGFORMER_MODEL trỏ tới thư mục đó. Xem mục "
    "'Xử lý lỗi thường gặp' trong README."
)


LEGACY_HINT = (
    "Model '{model_name}' lưu bằng định dạng pickle cũ nên PyTorch mới từ chối đọc (vì lý do an toàn). "
    "Chạy MỘT lần: python -m scripts.convert_model (đổi sang safetensors, lưu vào thư mục model-longformer/). "
    "Script đó chấp nhận rủi ro của pickle, nên chạy trên Colab hoặc chỉ với model bạn tin tưởng. "
    "Sau đó chạy lại python main.py."
)


def load_model(model_name=MODEL_NAME):
    """Nạp tokenizer và model hỏi đáp, đưa lên thiết bị, bật chế độ dùng (eval)."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = LongformerForQuestionAnswering.from_pretrained(model_name).to(device).eval()
    except pickle.UnpicklingError as error:
        raise RuntimeError(LEGACY_HINT.format(model_name=model_name)) from error
    except (OSError, RuntimeError) as error:
        raise RuntimeError(DOWNLOAD_HINT.format(model_name=model_name)) from error
    if device.type == "cuda":
        model = model.half()  # T4: fp16 cho nhanh và nhẹ
    return tokenizer, model

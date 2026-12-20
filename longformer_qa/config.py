"""Hằng số và thiết bị dùng chung cho cả package."""
import os
from pathlib import Path

import torch

SEED = 42
torch.manual_seed(SEED)

# Longformer đã finetune SQuAD v2: biết trả lời "không có đáp án". Chỉ hiểu tiếng Anh.
HUB_MODEL_NAME = "mrm8488/longformer-base-4096-finetuned-squadv2"
# Nhánh main của model chỉ có pytorch_model.bin (pickle cũ, PyTorch mới từ chối đọc). Commit này là bản safetensors do
# bot chính thức của Hugging Face (SFconvertbot) tạo ở pull request #5; ghim theo mã commit để nội dung không đổi.
HUB_REVISION = "c36efccfeb4229f91f0b14bc2cd51e56f061afb5"
# Thư mục model đã đổi sang safetensors bằng `python -m scripts.convert_model`: nếu có thì dùng nó thay vì tải từ Hugging Face.
LOCAL_MODEL_DIR = Path(__file__).resolve().parent.parent / "model-longformer"
# Biến môi trường LONGFORMER_MODEL (thư mục hoặc tên model) ghi đè mọi lựa chọn trên.
MODEL_NAME = os.environ.get("LONGFORMER_MODEL", str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else HUB_MODEL_NAME)
LONG_LEN = 4096  # độ dài tối đa của Longformer
CHUNK_LEN = 512  # độ dài của model kiểu BERT cổ điển
LONG_OVERLAP = 128  # chồng nhau giữa hai cửa sổ khi hợp đồng dài hơn 4096 token
MAX_ANSWER_TOKENS = 30
TOP_K = 20  # chỉ thử 20 vị trí đầu/cuối tốt nhất cho nhanh

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hợp đồng thật của bộ CUAD (CC BY 4.0), kèm đáp án chuẩn do luật sư gán nhãn. Tạo bằng scripts/prepare_data.py.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "cuad-mau.json"

"""Đổi checkpoint pickle cũ của model sang safetensors, chạy MỘT lần.

Vì sao cần: model `mrm8488/longformer-base-4096-finetuned-squadv2` lưu bằng định dạng pickle cũ (trước PyTorch 1.6).
PyTorch mới từ chối đọc nó theo mặc định (`weights_only=True`) vì file pickle có thể chứa mã độc.

CẢNH BÁO: script này đọc file đó bằng `weights_only=False`, tức là CHẤP NHẬN rủi ro chạy mã trong file pickle.
Chỉ chạy trên Google Colab hoặc máy bạn không ngại, và chỉ với model bạn tin tưởng.
Chạy xong, model nằm ở `model-longformer/` dưới dạng safetensors (an toàn), `main.py` tự dùng thư mục này.

Chạy (từ thư mục gốc của app): python -m scripts.convert_model
          python -m scripts.convert_model --source <thư mục hoặc tên model trên Hugging Face>
"""
import argparse
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, LongformerConfig, LongformerForQuestionAnswering

from longformer_qa.config import HUB_MODEL_NAME, LOCAL_MODEL_DIR


def find_checkpoint(source):
    """Trả về đường dẫn file pytorch_model.bin: trong thư mục cục bộ, hoặc tải từ Hugging Face."""
    if Path(source).is_dir():
        return Path(source) / "pytorch_model.bin"
    return Path(hf_hub_download(source, "pytorch_model.bin"))


def main(source=HUB_MODEL_NAME, output_dir=LOCAL_MODEL_DIR):
    config = LongformerConfig.from_pretrained(source)
    state_dict = torch.load(find_checkpoint(source), map_location="cpu", weights_only=False)  # rủi ro đã nói ở đầu file
    model = LongformerForQuestionAnswering(config)
    result = model.load_state_dict(state_dict, strict=False)
    if result.missing_keys:
        raise SystemExit(f"Checkpoint thiếu trọng số, không đổi được: {result.missing_keys[:5]}")
    AutoTokenizer.from_pretrained(source).save_pretrained(output_dir)
    model.save_pretrained(output_dir)  # mặc định lưu safetensors
    print(f"Đã lưu model dạng safetensors vào {output_dir}. Giờ chạy: python main.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=HUB_MODEL_NAME, help="thư mục hoặc tên model trên Hugging Face")
    main(parser.parse_args().source)

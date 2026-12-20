"""Điểm vào của app hỏi đáp hợp đồng bằng Longformer.

Chạy: python main.py            (máy cá nhân)
      python main.py --share    (Colab: tạo link công khai để cả lớp mở)
"""
import argparse

from longformer_qa.model import load_model
from longformer_qa.ui import build_demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="tạo link công khai (dùng trên Colab)")
    args = parser.parse_args()
    tokenizer, model = load_model()
    build_demo(tokenizer, model).launch(share=args.share)


if __name__ == "__main__":
    main()

"""Đo Longformer và chunk 512 trên TOÀN BỘ hợp đồng mẫu và in bảng so sánh.

Chạy (từ thư mục gốc của app, nên dùng Colab T4): python -m scripts.evaluate_all
"""
from longformer_qa.config import CHUNK_LEN, LONG_LEN, LONG_OVERLAP
from longformer_qa.data import load_contracts
from longformer_qa.evaluation import evaluate_dataset
from longformer_qa.model import load_model

CONFIGS = [
    (f"Longformer {LONG_LEN}", LONG_LEN, LONG_OVERLAP),
    (f"Chunk {CHUNK_LEN}, overlap 0", CHUNK_LEN, 0),
    (f"Chunk {CHUNK_LEN}, overlap 64", CHUNK_LEN, 64),
    (f"Chunk {CHUNK_LEN}, overlap 128", CHUNK_LEN, 128),
]


def main():
    tokenizer, model = load_model()
    contracts = load_contracts()
    print(f"{'Cấu hình':<28}{'Số câu':>8}{'Đúng':>8}{'F1':>8}{'Lượt chạy':>11}{'Giây/câu':>10}")
    for name, max_length, overlap in CONFIGS:
        stats = evaluate_dataset(tokenizer, model, contracts, max_length, overlap)
        print(
            f"{name:<28}{stats['num_questions']:>8}{stats['accuracy']:>8.0%}{stats['mean_f1']:>8.2f}"
            f"{stats['mean_passes']:>11.1f}{stats['mean_seconds']:>10.2f}"
        )


if __name__ == "__main__":
    main()

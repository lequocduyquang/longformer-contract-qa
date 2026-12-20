"""Đọc hợp đồng mẫu và tra đáp án chuẩn."""
import json

from longformer_qa.config import DATA_PATH


def load_contracts(path=DATA_PATH):
    """Đọc danh sách hợp đồng (title, num_tokens, text, questions) từ file JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def find_gold_answers(contract, question):
    """Tìm đáp án chuẩn của câu hỏi trong hợp đồng đã chọn; None nếu là câu hỏi tự gõ (không có đáp án chuẩn)."""
    for item in contract["questions"]:
        if item["question"] == question:
            return item["answers"]
    return None

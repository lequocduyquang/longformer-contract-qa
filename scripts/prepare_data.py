"""Tạo data/cuad-mau.json: vài hợp đồng THẬT từ bộ CUAD (CC BY 4.0) kèm đáp án chuẩn do luật sư gán nhãn.

Chỉ giảng viên chạy một lần (tải ~105 MB từ Zenodo). Học viên dùng sẵn file data/cuad-mau.json.
Chạy (từ thư mục gốc của app): python -m scripts.prepare_data                      (tự tải về)
      python -m scripts.prepare_data --zip CUAD_v1.zip    (dùng file đã tải sẵn)
"""
import argparse
import io
import json
import re
import urllib.request
import zipfile

from transformers import AutoTokenizer

from longformer_qa.config import DATA_PATH, MODEL_NAME

# ## 1. Cấu hình
CUAD_URL = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
OUTPUT_PATH = DATA_PATH
MIN_TOKENS, MAX_TOKENS = 2000, 3500  # dài hơn nhiều so với 512, nhưng vẫn vừa 4096
NUM_CONTRACTS = 8

# Nhãn của CUAD -> câu hỏi tự nhiên (chọn các nhãn có đáp án ngắn, hợp hỏi đáp trích đoạn)
CATEGORY_QUESTIONS = {
    "Document Name": "What is the name of this contract?",
    "Parties": "Who are the parties to this contract?",
    "Agreement Date": "On what date was this contract signed?",
    "Effective Date": "When does this contract become effective?",
    "Expiration Date": "When does this contract expire?",
    "Renewal Term": "What is the renewal term?",
    "Governing Law": "Which law governs this contract?",
    "Notice Period To Terminate Renewal": "How many days of notice are needed to terminate the renewal?",
}


# ## 2. Tải và lọc
def download_cuad_json(zip_path=None):
    """Đọc file CUAD_v1.json (định dạng SQuAD) từ CUAD_v1.zip: file có sẵn hoặc tải về bộ nhớ."""
    if zip_path:
        archive = zipfile.ZipFile(zip_path)
    else:
        with urllib.request.urlopen(CUAD_URL, timeout=300) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
    name = next(n for n in archive.namelist() if n.endswith("CUAD_v1.json"))
    return json.loads(archive.read(name))["data"]


def collect_questions(qas):
    """Với mỗi nhãn đã chọn, lấy câu hỏi tự nhiên và danh sách đáp án chuẩn (có thể rỗng)."""
    questions = []
    for qa in qas:
        category = re.search(r'related to "(.+?)"', qa["question"]).group(1)
        if category in CATEGORY_QUESTIONS:
            questions.append({
                "category": category,
                "question": CATEGORY_QUESTIONS[category],
                "answers": [{"text": a["text"], "start": a["answer_start"]} for a in qa["answers"]],
            })
    return questions


def main(zip_path=None):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    picked = []
    for item in download_cuad_json(zip_path):
        paragraph = item["paragraphs"][0]
        num_tokens = len(tokenizer(paragraph["context"])["input_ids"])
        questions = collect_questions(paragraph["qas"])
        num_answered = sum(1 for q in questions if q["answers"])
        if MIN_TOKENS <= num_tokens <= MAX_TOKENS and num_answered >= 5 and "Governing Law" in {q["category"] for q in questions if q["answers"]}:
            picked.append({"title": item["title"], "num_tokens": num_tokens, "text": paragraph["context"], "questions": questions})
    picked.sort(key=lambda c: c["title"])
    step = max(1, len(picked) // NUM_CONTRACTS)  # lấy rải đều thay vì 8 cái đầu cùng loại
    picked = picked[::step][:NUM_CONTRACTS]
    OUTPUT_PATH.write_text(json.dumps(picked, ensure_ascii=False, indent=1), encoding="utf-8")
    for contract in picked:
        print(contract["num_tokens"], "token |", contract["title"][:70])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", help="đường dẫn CUAD_v1.zip đã tải sẵn")
    main(parser.parse_args().zip)

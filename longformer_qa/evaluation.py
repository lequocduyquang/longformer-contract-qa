"""So đáp án của model với đáp án chuẩn, và đo trên cả bộ hợp đồng."""
import re
from collections import Counter

from longformer_qa.qa import answer_question


def is_correct(result, gold_answers):
    """Đúng nếu đoạn model chọn chạm vào một đáp án chuẩn; nếu không có đáp án chuẩn thì đúng khi model nói "không có"."""
    if not gold_answers:
        return not result["found"]
    if not result["found"]:
        return False
    return any(
        result["char_start"] < gold["start"] + len(gold["text"]) and gold["start"] < result["char_end"]
        for gold in gold_answers
    )


def normalize_tokens(text):
    """Chữ thường, bỏ dấu câu, tách theo khoảng trắng (cách chuẩn hoá của SQuAD, đơn giản hoá)."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def token_f1(predicted, gold_texts):
    """F1 theo token giữa đáp án model và đáp án chuẩn (lấy điểm cao nhất nếu có nhiều đáp án chuẩn).

    Cả hai cùng rỗng (model nói "không có" và đúng là không có) thì 1.0; một bên rỗng thì 0.0.
    """
    if not gold_texts:
        return 1.0 if not normalize_tokens(predicted) else 0.0
    predicted_tokens = normalize_tokens(predicted)
    best = 0.0
    for gold_text in gold_texts:
        gold_tokens = normalize_tokens(gold_text)
        common = sum((Counter(predicted_tokens) & Counter(gold_tokens)).values())
        if common == 0:
            continue
        precision, recall = common / len(predicted_tokens), common / len(gold_tokens)
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def evaluate_dataset(tokenizer, model, contracts, max_length, overlap):
    """Chạy mọi câu hỏi của mọi hợp đồng với một cấu hình cửa sổ; trả về thống kê gộp.

    Kết quả: num_questions, accuracy (tỉ lệ is_correct), mean_f1, mean_seconds, mean_passes.
    """
    correct, f1_scores, seconds, passes = [], [], [], []
    for contract in contracts:
        for item in contract["questions"]:
            result = answer_question(tokenizer, model, item["question"], contract["text"], max_length, overlap)
            correct.append(is_correct(result, item["answers"]))
            f1_scores.append(token_f1(result["text"], [gold["text"] for gold in item["answers"]]))
            seconds.append(result["seconds"])
            passes.append(result["num_passes"])
    count = len(correct)
    return {
        "num_questions": count, "accuracy": sum(correct) / count, "mean_f1": sum(f1_scores) / count,
        "mean_seconds": sum(seconds) / count, "mean_passes": sum(passes) / count,
    }

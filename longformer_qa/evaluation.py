"""So đáp án của model với đáp án chuẩn, và đo trên cả bộ hợp đồng."""
import re
from collections import Counter

from longformer_qa.qa import answer_question


def is_correct(result, gold_answers):
    """TODO 5: model trả lời đúng không?

    - gold_answers là danh sách {"text", "start"}; "start" là vị trí ký tự đầu của đáp án chuẩn trong hợp đồng.
    - Không có đáp án chuẩn (danh sách rỗng): đúng khi model nói không tìm thấy (result["found"] là False).
    - Có đáp án chuẩn: đúng khi đoạn model chọn [char_start, char_end) CHẠM (giao nhau) với ít nhất một đáp án chuẩn.
    Trả về True hoặc False.
    """
    ...


def normalize_tokens(text):
    """Chữ thường, bỏ dấu câu, tách theo khoảng trắng (cách chuẩn hoá của SQuAD, đơn giản hoá)."""
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


def token_f1(predicted, gold_texts):
    """TODO 6: F1 theo token giữa đáp án model và đáp án chuẩn (khắt khe hơn is_correct).

    - Dùng normalize_tokens (cho sẵn) để chuẩn hoá cả hai bên.
    - precision = token chung / token của model; recall = token chung / token của đáp án chuẩn; F1 = 2PR / (P + R).
    - Token chung đếm theo số lần xuất hiện (collections.Counter, phép `&`).
    - Có nhiều đáp án chuẩn: lấy F1 cao nhất. Không có đáp án chuẩn: 1.0 nếu model cũng nói rỗng, ngược lại 0.0.
    """
    ...


def evaluate_dataset(tokenizer, model, contracts, max_length, overlap):
    """TODO 7: chạy MỌI câu hỏi của MỌI hợp đồng với một cấu hình cửa sổ, trả về thống kê gộp.

    Với mỗi câu hỏi: gọi answer_question, rồi tính is_correct và token_f1 (so với [g["text"] for g in item["answers"]]).
    Trả về dict có đúng các khoá: num_questions, accuracy (tỉ lệ is_correct), mean_f1, mean_seconds, mean_passes.
    Kết quả này là bảng chứng cứ để trả lời: Longformer có thật sự hơn chunk 512 không?
    """
    ...

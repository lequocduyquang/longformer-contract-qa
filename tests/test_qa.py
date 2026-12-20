"""Test từng hàm nhỏ của lõi hỏi đáp (TODO 1 đến 3)."""
import torch

from longformer_qa.qa import create_question_global_mask, find_best_span, has_answer


def test_todo1_question_global_mask():
    mask = create_question_global_mask([0, 11, 12, 2, 2, 31, 32, 2], sep_token_id=2)
    assert mask is not None, "create_question_global_mask chưa trả về gì: viết code và nhớ `return`"
    assert mask.shape == (1, 8), "mặt nạ phải có shape (1, độ dài chuỗi)"
    assert mask.tolist() == [[1, 1, 1, 1, 0, 0, 0, 0]], "global từ đầu chuỗi tới SEP ĐẦU TIÊN (gồm cả SEP), phần còn lại là 0"
    assert mask.dtype == torch.long


def test_todo2_find_best_span_picks_highest_total_score():
    start_logits = torch.tensor([0.0, 0.0, 5.0, 1.0, 0.0, 0.0])
    end_logits = torch.tensor([0.0, 0.0, 1.0, 6.0, 0.0, 0.0])
    context_pos = torch.tensor([2, 3, 4, 5])  # vị trí 0, 1 là câu hỏi, không được chọn
    offsets = [(0, 0), (0, 0), (10, 15), (16, 20), (21, 25), (26, 30)]
    score, char_start, char_end = find_best_span(start_logits, end_logits, context_pos, offsets)
    assert (score, char_start, char_end) == (11.0, 10, 20), "đáp án là token 2 tới token 3: điểm 5 + 6, ký tự 10 tới 20"


def test_todo2_find_best_span_ignores_end_before_start_and_question_tokens():
    start_logits = torch.tensor([9.0, 9.0, 0.0, 0.0, 5.0, 0.0])  # điểm cao ở vị trí câu hỏi (0, 1) phải bị bỏ qua
    end_logits = torch.tensor([9.0, 9.0, 0.0, 6.0, 1.0, 0.0])  # cuối tốt nhất (3) đứng TRƯỚC đầu tốt nhất (4): không hợp lệ
    context_pos = torch.tensor([2, 3, 4, 5])
    offsets = [(0, 0), (0, 0), (10, 15), (16, 20), (21, 25), (26, 30)]
    score, char_start, char_end = find_best_span(start_logits, end_logits, context_pos, offsets)
    assert (char_start, char_end) == (21, 25) and score == 6.0, "cuối phải đứng sau hoặc trùng đầu, và chỉ xét phần hợp đồng"


def test_todo3_has_answer_threshold():
    assert has_answer(2.0, 1.0) is True and has_answer(1.0, 2.0) is False, "có đáp án khi điểm đáp án > điểm 'không có'"
    assert has_answer(2.0, 1.0, threshold=1.5) is False, "ngưỡng cộng vào điểm 'không có'"

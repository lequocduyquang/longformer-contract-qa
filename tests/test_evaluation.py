from longformer_qa.data import find_gold_answers, load_contracts
from longformer_qa.evaluation import is_correct, token_f1

GOLD = [{"text": "abc", "start": 100}]


def test_todo5_overlap_with_gold_is_correct():
    assert is_correct({"found": True, "char_start": 90, "char_end": 101}, GOLD) is True, "đoạn [90, 101) chạm đáp án chuẩn bắt đầu ở 100"


def test_todo5_no_overlap_is_wrong():
    assert is_correct({"found": True, "char_start": 0, "char_end": 50}, GOLD) is False, "đoạn [0, 50) không chạm đáp án ở 100"


def test_todo5_empty_gold_expects_not_found():
    assert is_correct({"found": False}, []) is True, "không có đáp án chuẩn và model nói không có: đúng"
    assert is_correct({"found": True, "char_start": 0, "char_end": 5}, []) is False, "không có đáp án chuẩn mà model vẫn trả lời: sai"


def test_every_listed_question_has_gold_entry():
    for contract in load_contracts():
        assert all(find_gold_answers(contract, q["question"]) is not None for q in contract["questions"])


def test_todo6_token_f1_exact_partial_and_miss():
    assert token_f1("New York", ["new york!"]) == 1.0
    assert abs(token_f1("the State of New York", ["New York"]) - 2 * (2 / 5) * 1 / (2 / 5 + 1)) < 1e-9
    assert token_f1("Delaware", ["New York"]) == 0.0


def test_todo6_token_f1_takes_best_gold_and_handles_empty():
    assert token_f1("Delaware", ["New York", "Delaware"]) == 1.0
    assert token_f1("", []) == 1.0
    assert token_f1("something", []) == 0.0
    assert token_f1("", ["New York"]) == 0.0

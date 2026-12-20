"""Test hàm tô đáp án (TODO 4)."""
from longformer_qa.visualization import to_highlight

CONTEXT = "The law of New York governs."


def test_todo4_highlight_marks_answer():
    result = {"found": True, "char_start": 11, "char_end": 19}
    expected = [("The law of ", None), ("New York", "đáp án"), (" governs.", None)]
    assert to_highlight(CONTEXT, result) == expected, "tách thành 3 đoạn: trước đáp án, đáp án (nhãn 'đáp án'), sau đáp án"


def test_todo4_highlight_not_found_returns_whole_text():
    assert to_highlight(CONTEXT, {"found": False}) == [(CONTEXT, None)]

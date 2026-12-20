from longformer_qa.config import CHUNK_LEN, LONG_LEN, LONG_OVERLAP
from longformer_qa.evaluation import evaluate_dataset
from longformer_qa.qa import answer_question
from longformer_qa.ui import build_demo
from longformer_qa.visualization import describe, draw_map, to_highlight


def run_both(tokenizer, model, contract):
    question = contract["questions"][0]["question"]
    long_result = answer_question(tokenizer, model, question, contract["text"], LONG_LEN, LONG_OVERLAP)
    chunk_result = answer_question(tokenizer, model, question, contract["text"], CHUNK_LEN, 64)
    return long_result, chunk_result


def test_longformer_reads_whole_contract_in_one_pass(tokenizer, model, contract):
    long_result, chunk_result = run_both(tokenizer, model, contract)
    assert contract["num_tokens"] < LONG_LEN
    assert long_result["num_passes"] == 1
    assert chunk_result["num_passes"] >= 5


def test_chunks_stay_inside_contract_and_highlight_keeps_text(tokenizer, model, contract):
    context = contract["text"]
    for result in run_both(tokenizer, model, contract):
        assert all(0 <= start < end <= len(context) for start, end in result["chunks"])
        assert "".join(text for text, _ in to_highlight(context, result)) == context


def test_rendering_and_ui_build(tokenizer, model, contract):
    long_result, chunk_result = run_both(tokenizer, model, contract)
    assert "lần chạy model" in describe(chunk_result, "x")
    assert draw_map(len(contract["text"]), long_result, chunk_result, contract["questions"][0]["answers"]) is not None
    assert build_demo(tokenizer, model) is not None


def test_todo7_evaluate_dataset_counts_every_question(tokenizer, model, contract):
    contracts = [contract]
    stats = evaluate_dataset(tokenizer, model, contracts, CHUNK_LEN, 64)
    assert stats["num_questions"] == len(contract["questions"])
    assert 0.0 <= stats["accuracy"] <= 1.0 and 0.0 <= stats["mean_f1"] <= 1.0
    assert stats["mean_passes"] >= 5



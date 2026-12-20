"""Giao diện Gradio."""
import gradio as gr

from longformer_qa.config import CHUNK_LEN, LONG_LEN, LONG_OVERLAP
from longformer_qa.data import find_gold_answers, load_contracts
from longformer_qa.evaluation import is_correct
from longformer_qa.qa import answer_question
from longformer_qa.visualization import describe, draw_map, to_highlight

CONTRACTS = load_contracts()


def build_demo(tokenizer, model):
    """Dựng giao diện Gradio; tokenizer và model được truyền vào để dễ kiểm thử."""
    contract_choices = [(f"{c['title'][:60]} ({c['num_tokens']} token)", i) for i, c in enumerate(CONTRACTS)]

    def pick_contract(contract_index):
        """Chọn hợp đồng thật: nạp văn bản, và gợi ý các câu hỏi đã có đáp án chuẩn."""
        contract = CONTRACTS[contract_index]
        questions = [item["question"] for item in contract["questions"]]
        return contract["text"], gr.Dropdown(choices=questions, value=questions[0])

    def ask(contract_index, question, context, overlap):
        if not question.strip() or not context.strip():
            raise gr.Error("Cần nhập cả hợp đồng và câu hỏi.")
        gold_answers = find_gold_answers(CONTRACTS[contract_index], question) if context == CONTRACTS[contract_index]["text"] else None
        long_result = answer_question(tokenizer, model, question, context, LONG_LEN, LONG_OVERLAP)
        chunk_result = answer_question(tokenizer, model, question, context, CHUNK_LEN, int(overlap))
        num_tokens = len(tokenizer(context)["input_ids"])
        info = f"Hợp đồng dài **{num_tokens} token**. Nếu hơn {LONG_LEN}, Longformer cũng phải chia cửa sổ."
        verdicts = [None, None]
        if gold_answers is not None:
            gold_text = " | ".join(g["text"] for g in gold_answers) or "không có đáp án"
            info += f"\n\nĐáp án chuẩn (luật sư gán nhãn): **{gold_text[:300]}**"
            verdicts = [is_correct(long_result, gold_answers), is_correct(chunk_result, gold_answers)]
        return (
            info,
            describe(long_result, "Longformer: đọc cả hợp đồng một lượt", verdicts[0]), to_highlight(context, long_result),
            describe(chunk_result, f"Cắt chunk {CHUNK_LEN}, overlap {int(overlap)}", verdicts[1]), to_highlight(context, chunk_result),
            draw_map(len(context), long_result, chunk_result, gold_answers),
        )

    with gr.Blocks(title="Hỏi đáp hợp đồng với Longformer") as demo:
        gr.Markdown(
            "# Hỏi đáp hợp đồng thật với Longformer\n"
            "Cùng một model, cùng cách hỏi. Chỉ khác **độ dài cửa sổ**: một lượt 4096 token hay nhiều lượt 512 token. "
            "Hợp đồng lấy từ bộ CUAD (hợp đồng thật nộp cho cơ quan chứng khoán Mỹ, có đáp án chuẩn do luật sư gán nhãn). "
            "Văn bản và câu hỏi bằng **tiếng Anh** (model huấn luyện trên tiếng Anh)."
        )
        with gr.Row():
            with gr.Column(scale=3):
                contract_dropdown = gr.Dropdown(contract_choices, value=0, label="Chọn hợp đồng thật (hoặc dán hợp đồng của bạn vào ô dưới)")
                context_box = gr.Textbox(value=CONTRACTS[0]["text"], lines=16, label="Hợp đồng")
            with gr.Column(scale=2):
                first_questions = [item["question"] for item in CONTRACTS[0]["questions"]]
                question_box = gr.Dropdown(first_questions, value=first_questions[0], allow_custom_value=True, label="Câu hỏi (chọn câu có đáp án chuẩn, hoặc tự gõ)")
                overlap_slider = gr.Slider(0, 256, value=64, step=32, label="Overlap của chunk 512 (token). Thử kéo về 0")
                ask_button = gr.Button("Hỏi", variant="primary")
        info_box = gr.Markdown()
        with gr.Row():
            with gr.Column():
                long_summary = gr.Markdown()
                long_text = gr.HighlightedText(color_map={"đáp án": "#f6c344"}, show_legend=False, label="Longformer")
            with gr.Column():
                chunk_summary = gr.Markdown()
                chunk_text = gr.HighlightedText(color_map={"đáp án": "#f6c344"}, show_legend=False, label="Chunk 512")
        map_plot = gr.Plot(label="Bản đồ cửa sổ")
        contract_dropdown.change(pick_contract, inputs=[contract_dropdown], outputs=[context_box, question_box])
        ask_button.click(
            ask, inputs=[contract_dropdown, question_box, context_box, overlap_slider],
            outputs=[info_box, long_summary, long_text, chunk_summary, chunk_text, map_plot],
        )
    return demo

"""Hiển thị kết quả: tô đáp án, tóm tắt markdown, bản đồ cửa sổ."""
import matplotlib

matplotlib.use("Agg")  # vẽ ra ảnh, không cần cửa sổ
import matplotlib.pyplot as plt


def to_highlight(context, result):
    """TODO 4: chia hợp đồng thành các đoạn (văn bản, nhãn) cho gr.HighlightedText.

    Nếu có đáp án: [(trước đáp án, None), (đáp án, "đáp án"), (sau đáp án, None)] theo result["char_start"], result["char_end"].
    Nếu không: [(toàn bộ hợp đồng, None)]. Ghép các đoạn lại phải ra đúng văn bản gốc.
    """
    if not result["found"]:
        return [(context, None)]
    start, end = result["char_start"], result["char_end"]
    return [(context[:start], None), (context[start:end], "đáp án"), (context[end:], None)]


def describe(result, title, correct=None):
    """Tóm tắt một chế độ chạy bằng vài dòng markdown; `correct` là kết quả so với đáp án chuẩn (None nếu không có)."""
    answer = f"**{result['text']}**" if result["found"] else "*không tìm thấy đáp án trong văn bản*"
    verdict = "" if correct is None else (" ✅ khớp đáp án chuẩn" if correct else " ❌ lệch đáp án chuẩn")
    return (
        f"### {title}\n"
        f"Đáp án: {answer}{verdict}\n\n"
        f"Điểm đáp án {result['score']:.1f} so với điểm \"không có\" {result['null_score']:.1f} | "
        f"**{result['num_passes']} lần chạy model** | {result['seconds']:.2f} giây"
    )


def draw_map(context_length, long_result, chunk_result, gold_answers=None):
    """Vẽ bản đồ hợp đồng: mỗi thanh là một cửa sổ model nhìn thấy, vạch đỏ là chỗ đáp án."""
    fig, ax = plt.subplots(figsize=(9, 2.4))
    for row, (label, result) in enumerate([("Cắt chunk 512", chunk_result), ("Longformer 4096", long_result)]):
        for k, (start, end) in enumerate(result["chunks"]):
            ax.barh(row, end - start, left=start, height=0.55, color="#4c78a8", alpha=0.45 if k % 2 else 0.8, edgecolor="white")
        if result["found"]:
            ax.vlines((result["char_start"] + result["char_end"]) / 2, row - 0.4, row + 0.4, color="#e45756", linewidth=3)
    for gold in gold_answers or []:  # vạch xanh lá: đáp án chuẩn của luật sư
        ax.vlines(gold["start"] + len(gold["text"]) / 2, -0.5, 1.5, color="#54a24b", linestyle="--", linewidth=2)
    ax.set_yticks([0, 1], ["Cắt chunk 512", "Longformer 4096"])
    ax.set_xlim(0, context_length)
    ax.set_xlabel("Vị trí trong hợp đồng (ký tự). xanh dương = cửa sổ model nhìn, đỏ = đáp án model, xanh lá = đáp án chuẩn")
    fig.tight_layout()
    plt.close(fig)  # đóng ngay để không rò rỉ bộ nhớ khi app chạy lâu; Gradio vẫn vẽ được từ đối tượng fig
    return fig

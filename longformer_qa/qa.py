"""Hỏi đáp trích đoạn: chia hợp đồng thành cửa sổ, chạy model trên từng cửa sổ, chọn đáp án tốt nhất."""
import time

import torch

from longformer_qa.config import MAX_ANSWER_TOKENS, TOP_K, device


def create_question_global_mask(ids_list, sep_token_id):
    """TODO 1: tạo global attention mask cho MỘT chuỗi (câu hỏi + hợp đồng).

    Câu hỏi (từ đầu chuỗi tới SEP ĐẦU TIÊN, gồm cả SEP) là global = 1; phần hợp đồng là 0.
    Trả về tensor kiểu long, shape (1, len(ids_list)), nằm trên `device`.
    Gợi ý: torch.zeros(...), ids_list.index(sep_token_id). Cùng ý với bài 02, TODO 4.
    """
    global_mask = torch.zeros(1, len(ids_list), dtype=torch.long, device=device)
    global_mask[0, : ids_list.index(sep_token_id) + 1] = 1
    return global_mask


def find_best_span(start_logits, end_logits, context_pos, offsets):
    """TODO 2: tìm đoạn (token đầu, token cuối) có tổng điểm cao nhất trong PHẦN HỢP ĐỒNG.

    - start_logits, end_logits: tensor điểm của từng token trong cửa sổ.
    - context_pos: tensor vị trí các token thuộc hợp đồng (bỏ câu hỏi và token đặc biệt).
    - offsets: danh sách (ký tự đầu, ký tự cuối) của từng token.
    Điều kiện hợp lệ: đầu <= cuối < đầu + MAX_ANSWER_TOKENS. Điểm của đoạn = start_logits[đầu] + end_logits[cuối].
    Để nhanh, chỉ thử TOP_K vị trí đầu và TOP_K vị trí cuối tốt nhất (tensor.topk).
    Trả về (điểm, ký tự đầu, ký tự cuối); nếu không có đoạn hợp lệ thì (-inf, 0, 0).
    """
    top_starts = context_pos[start_logits[context_pos].topk(min(TOP_K, len(context_pos))).indices]
    top_ends = context_pos[end_logits[context_pos].topk(min(TOP_K, len(context_pos))).indices]
    best = (float("-inf"), 0, 0)
    for start in top_starts.tolist():
        for end in top_ends.tolist():
            if start <= end < start + MAX_ANSWER_TOKENS:
                score = (start_logits[start] + end_logits[end]).item()
                if score > best[0]:
                    best = (score, offsets[start][0], offsets[end][1])
    return best


def has_answer(best_score, null_score, threshold=0.0):
    """TODO 3: luật của SQuAD v2. Có đáp án khi điểm đáp án tốt nhất vượt điểm "không có" cộng ngưỡng.

    Trả về True hoặc False.
    """
    return best_score > null_score + threshold


def encode_windows(tokenizer, question, context, max_length, overlap):
    """TODO 4: chia (câu hỏi + hợp đồng) thành các cửa sổ <= max_length token, chồng nhau `overlap` token.

    Đây chính là chỗ Longformer khác chunk 512: max_length=4096 thì hợp đồng thường chỉ còn 1 cửa sổ.
    Gọi tokenizer(question, context, ...) với: chỉ cắt phần hợp đồng (truncation="only_second"), max_length, stride=overlap,
    return_overflowing_tokens=True (trả nhiều cửa sổ), return_offsets_mapping=True (để biết vị trí ký tự của từng token).
    Trả về đúng đối tượng mà tokenizer trả về.
    """
    return tokenizer(
        question, context, truncation="only_second", max_length=max_length, stride=overlap,
        return_overflowing_tokens=True, return_offsets_mapping=True,
    )


def run_window(model, input_ids, global_mask):
    """TODO 5: chạy model trên MỘT cửa sổ, trả về (start_logits, end_logits).

    - input_ids và global_mask: tensor shape (1, độ dài cửa sổ). Không cần tính gradient.
    - Phải truyền cả attention_mask (toàn 1) và global_attention_mask=global_mask vào model: đây là chỗ Longformer dùng global attention.
    - Trả về hai tensor 1 chiều (độ dài cửa sổ), kiểu float32, nằm trên CPU (out.start_logits[0], out.end_logits[0]).
    """
    with torch.no_grad():
        out = model(input_ids, attention_mask=torch.ones_like(input_ids), global_attention_mask=global_mask)
    return out.start_logits[0].float().cpu(), out.end_logits[0].float().cpu()


def answer_question(tokenizer, model, question, context, max_length, overlap):
    """Cắt hợp đồng thành các cửa sổ <= max_length token (chồng nhau `overlap` token), hỏi từng cửa sổ.

    Trả về dict: text, found, score, null_score, char_start, char_end,
    chunks (khoảng ký tự mỗi cửa sổ phủ), num_passes, seconds.
    """
    start_time = time.perf_counter()
    enc = encode_windows(tokenizer, question, context, max_length, overlap)
    best_score, char_start, char_end = float("-inf"), 0, 0
    min_null_score = float("inf")
    chunks = []
    for i, ids_list in enumerate(enc["input_ids"]):
        offsets = enc["offset_mapping"][i]
        context_pos = torch.tensor([j for j, seq in enumerate(enc.sequence_ids(i)) if seq == 1])
        chunks.append((offsets[context_pos[0]][0], offsets[context_pos[-1]][1]))

        input_ids = torch.tensor([ids_list], device=device)
        global_mask = create_question_global_mask(ids_list, tokenizer.sep_token_id)
        start_logits, end_logits = run_window(model, input_ids, global_mask)

        min_null_score = min(min_null_score, (start_logits[0] + end_logits[0]).item())  # vị trí 0 = <s> = "không có"
        score, span_start, span_end = find_best_span(start_logits, end_logits, context_pos, offsets)
        if score > best_score:
            best_score, char_start, char_end = score, span_start, span_end

    found = has_answer(best_score, min_null_score)
    return {
        "score": best_score, "null_score": min_null_score, "found": found,
        "char_start": char_start, "char_end": char_end, "chunks": chunks,
        "text": context[char_start:char_end] if found else "",
        "num_passes": len(chunks), "seconds": time.perf_counter() - start_time,
    }

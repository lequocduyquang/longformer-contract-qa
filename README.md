# Đáp án: app hỏi đáp hợp đồng thật với Longformer

> **Nhánh `main` = nhánh `develop` với 7 TODO đã được điền.** So sánh hai nhánh (`git diff develop main`) sẽ thấy đúng phần thân của 7 hàm, không có gì khác ngoài README này. Nếu bạn đang làm bài, hãy ở nhánh `develop`.

Bạn nhận một app đã dựng sẵn khung (giao diện, nạp model, đọc dữ liệu). **Phần lõi bị bỏ trống: 7 TODO.** Điền xong, app chạy được và bạn tự đo xem Longformer có thật sự hơn cắt chunk 512 hay không.

Dữ liệu: hợp đồng thật của bộ CUAD (CC BY 4.0, The Atticus Project), mỗi câu hỏi có đáp án chuẩn do luật sư gán nhãn. Model chỉ hiểu **tiếng Anh**.

## Cách làm

1. `pip install -r requirements.txt -r requirements-dev.txt`
2. `pytest` (lúc đầu **gần như mọi test đều báo lỗi**, đó là bình thường: test viết trước, code điền sau).
3. Mở file có `TODO`, đọc docstring (có gợi ý), điền code, chạy lại `pytest` cho tới khi xanh hết.
4. Chạy app: `python main.py` (Colab: `python main.py --share`). Thử vài hợp đồng và câu hỏi.
5. Chạy `python -m scripts.evaluate_all` trên Colab T4, **chép bảng kết quả** vào phần "Nhận xét" bên dưới.

## 7 TODO

| # | Hàm | File | Test | Ý chính |
|---|---|---|---|---|
| 1 | `create_question_global_mask` | `longformer_qa/qa.py` | `tests/test_qa.py` | Global attention cho câu hỏi (giống bài 02, TODO 4) |
| 2 | `find_best_span` | `longformer_qa/qa.py` | `tests/test_qa.py` | Chọn đoạn đáp án: đầu <= cuối < đầu + 30, chỉ trong phần hợp đồng |
| 3 | `has_answer` | `longformer_qa/qa.py` | `tests/test_qa.py` | Luật "không có đáp án" của SQuAD v2 |
| 4 | `to_highlight` | `longformer_qa/visualization.py` | `tests/test_visualization.py` | Tách văn bản để tô vàng đáp án |
| 5 | `is_correct` | `longformer_qa/evaluation.py` | `tests/test_evaluation.py` | Đoạn model chọn có chạm đáp án chuẩn không |
| 6 | `token_f1` | `longformer_qa/evaluation.py` | `tests/test_evaluation.py` | Thước đo khắt khe hơn `is_correct` |
| 7 | `evaluate_dataset` | `longformer_qa/evaluation.py` | `tests/test_pipeline.py` | Đo cả bộ hợp đồng, ra bảng chứng cứ |

Thứ tự gợi ý: 1, 2, 3 (chạy được model) → 4 (app tô đáp án) → 5, 6 → 7 (bảng so sánh).

## Câu hỏi nghĩ thêm (không có test, ghi vài dòng trả lời)

1. `is_correct` chỉ cần **chạm** đáp án chuẩn. Một đoạn dài 30 token bao trùm đáp án có được tính đúng không? So `accuracy` và `mean_f1` trong bảng: chênh nhiều thì nói lên điều gì?
2. Khi chunk 512, mỗi chunk chạy riêng và code lấy **điểm "không có" nhỏ nhất** giữa các chunk. Điều đó làm chế độ chunk dễ trả lời hơn hay khó hơn so với Longformer? Thử đổi `threshold` của `has_answer` để kiểm tra.
3. Câu hỏi nào Longformer đúng mà chunk sai, và ngược lại? Đáp án nằm ở đâu trong hợp đồng (đầu, giữa, cuối)? Overlap 0, 64, 128 ảnh hưởng thế nào?
4. Bảng đo có 64 câu hỏi từ 8 hợp đồng: có đủ để kết luận không? Điều gì có thể làm kết quả của bạn lệch?

## Mở rộng (chọn một nếu còn thời gian)

- Thêm slider ngưỡng "không có đáp án" vào `ui.py` và truyền xuống `has_answer`.
- Viết `ui_fastapi.py`: cùng `longformer_qa.qa.answer_question`, nhưng trả JSON qua FastAPI. Lõi không phải sửa.
- Thêm hợp đồng thứ 9 của riêng bạn vào `data/cuad-mau.json` (cần đáp án chuẩn), đo lại.
- Tiếng Việt: model này không hiểu. Bạn nghĩ cần những gì để làm bản tiếng Việt?

## Nhận xét của bạn

(Dán bảng từ `scripts.evaluate_all` và trả lời các câu hỏi nghĩ thêm ở đây.)

## Chạy

Colab T4 (khuyên dùng khi dạy, mỗi học viên một link):

```
!pip -q install -r requirements.txt
!python main.py --share
```

Máy cá nhân: `pip install -r requirements.txt` rồi `python main.py` (CPU chạy được nhưng chậm hơn).

Model: `mrm8488/longformer-base-4096-finetuned-squadv2` (Longformer đã finetune SQuAD v2, biết trả lời "không có đáp án"). Chỉ hiểu **tiếng Anh**, nên hợp đồng và câu hỏi viết bằng tiếng Anh.

## Cấu trúc thư mục

```
app-hop-dong/
├── main.py                  # điểm vào: đọc tham số, nạp model, mở giao diện
├── longformer_qa/           # package chứa toàn bộ logic, mỗi file một trách nhiệm
│   ├── config.py            # hằng số, SEED, device, đường dẫn dữ liệu
│   ├── data.py              # đọc hợp đồng mẫu, tra đáp án chuẩn
│   ├── model.py             # nạp tokenizer và model
│   ├── qa.py                # chia cửa sổ, chạy model, chọn đáp án (lõi hỏi đáp)
│   ├── evaluation.py        # so với đáp án chuẩn, F1, đo cả bộ hợp đồng
│   ├── visualization.py     # tô đáp án, tóm tắt, bản đồ cửa sổ
│   └── ui.py                # giao diện Gradio
├── scripts/prepare_data.py  # giảng viên chạy một lần để tạo data/cuad-mau.json
├── scripts/evaluate_all.py  # đo Longformer và chunk trên toàn bộ hợp đồng, in bảng so sánh
├── data/cuad-mau.json
├── tests/                   # pytest, dùng model ngẫu nhiên
├── pyproject.toml           # cấu hình pytest
└── requirements.txt, requirements-dev.txt
```

Quy tắc phụ thuộc một chiều: `config` không import gì của package; `data`, `model`, `qa` chỉ import `config`; `evaluation` chỉ import `qa`; `visualization` độc lập; `ui` ghép tất cả; `main.py` chỉ gọi `model` và `ui`. Logic hỏi đáp (`qa.py`) không biết gì về Gradio nên có thể tái dùng hoặc thay giao diện (FastAPI, Streamlit) mà không sửa lõi.

## Kiểm thử

```
pip install -r requirements-dev.txt
pytest
```

Cần mạng để tải tokenizer, không tải trọng số. Test kiểm số lần chạy, tô đáp án không mất chữ, bản đồ vẽ được, hàm chấm khớp đáp án chuẩn, giao diện dựng được.

## Làm việc với Git

```
git clone https://github.com/lequocduyquang/longformer-contract-qa.git
cd longformer-contract-qa
git checkout develop              # bài tập nằm ở đây (nhánh mặc định)
git checkout -b ten-ban/todo      # tạo nhánh riêng của bạn, làm và commit ở đó
```

Nhánh `main` là bản đáp án đầy đủ: chỉ mở xem **sau khi** bạn đã tự làm hoặc kẹt thật sự.

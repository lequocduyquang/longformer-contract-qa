# App hỏi đáp hợp đồng thật với Longformer (BẢN ĐÁP ÁN, dành cho giảng viên)

**Nhánh `main` là bản đáp án đầy đủ.** Bản bài tập cho học viên (7 TODO, test báo lỗi cho tới khi điền) nằm ở nhánh `develop`. Ghi chú review của giảng viên: `REVIEW.md`. Demo trên lớp dùng nhánh này.

Ví dụ thực tế cho Buổi 13, dùng ở phần chốt (mục C2b của `kich-ban-giang-chi-tiet.html`, 5 phút) hoặc làm bài về nhà.

Dữ liệu là **hợp đồng thật** của bộ CUAD (Contract Understanding Atticus Dataset, giấy phép CC BY 4.0, The Atticus Project): các hợp đồng nộp cho cơ quan chứng khoán Mỹ, mỗi câu hỏi có **đáp án chuẩn do luật sư gán nhãn**. App chứa sẵn 8 hợp đồng dài 2.224 đến 3.473 token (`data/cuad-mau.json`), dài hơn nhiều so với 512 nên bị cắt thành 5 đến 8 chunk.

App chạy **cùng một model** theo hai cách và đặt cạnh nhau, rồi so với đáp án chuẩn (✅ khớp, ❌ lệch):

- **Longformer đọc cả hợp đồng một lượt** (cửa sổ 4096 token, 1 lần chạy model).
- **Cắt chunk 512** (kiểu BERT cổ điển, nhiều lần chạy).

Màn hình hiện đáp án tô vàng trong văn bản, điểm tin cậy, số lần chạy, thời gian, và "bản đồ cửa sổ" (xanh dương: model nhìn đoạn nào, đỏ: đáp án model, xanh lá: đáp án chuẩn). Có thể chọn hợp đồng thật, hoặc dán hợp đồng của bạn (khi đó không có đáp án chuẩn).

## Chạy

Colab T4 (khuyên dùng khi dạy, mỗi học viên một link):

```
!pip -q install -r requirements.txt
!python main.py --share
```

Máy cá nhân: `pip install -r requirements.txt` rồi `python main.py` (CPU chạy được nhưng chậm hơn).

Model: `mrm8488/longformer-base-4096-finetuned-squadv2` (Longformer đã finetune SQuAD v2, biết trả lời "không có đáp án"). Chỉ hiểu **tiếng Anh**, nên hợp đồng và câu hỏi viết bằng tiếng Anh.

## Gợi ý dùng trên lớp (cho phần chốt hoặc bài về nhà)

1. Hỏi "Which law governs this contract?": điều khoản luật áp dụng thường nằm ở cuối hợp đồng. Xem model nào tìm ra, nhìn vạch đỏ so với vạch xanh lá trên bản đồ.
2. Kéo overlap của chunk về 0, rồi hỏi các câu về ngày tháng và bên ký hợp đồng, xem có câu nào mà đáp án nằm đúng chỗ chunk cắt (giống tab 0 của simulator).
3. Chọn câu hỏi mà hợp đồng **không có** đáp án chuẩn (trong danh sách thường có vài nhãn trống): xem model có biết nói "không tìm thấy" không.
4. Dán hợp đồng dài hơn 4096 token: Longformer cũng phải chia cửa sổ. Đó là giới hạn của nó.

## Điều cần nói thật khi dạy

- **Chưa kiểm chất lượng đáp án với trọng số thật.** Máy giảng viên tải trọng số Hugging Face bị lỗi 403, nên test chạy bằng model ngẫu nhiên cùng kiến trúc, chỉ kiểm cấu trúc (số lần chạy, tô đáp án không mất chữ, bản đồ vẽ được, hàm chấm khớp). Giảng viên chạy thử trên Colab T4 trước giờ học, thử đủ 8 hợp đồng, ghi câu nào Longformer thắng, hòa, thua chunk, và sửa mục C2b của kịch bản cho khớp.
- **Không hứa Longformer luôn đáp án tốt hơn chunk.** Nếu đáp án nằm gọn trong một điều khoản, chunk 512 thường cũng đúng. Cái app cho thấy chắc chắn là: 1 lần chạy so với nhiều lần chạy, và chuyện đáp án bị cắt đôi khi overlap nhỏ. Còn chuyện kết quả hai bên có khác nhau không thì tuỳ câu hỏi, cứ để học viên tự thử.
- Dữ liệu đã chọn 8 hợp đồng rải đều theo tên (không chọn lọc theo việc model trả lời tốt hay không) và 8 loại câu hỏi ngắn (tên hợp đồng, các bên, ngày ký, ngày hiệu lực, ngày hết hạn, thời hạn gia hạn, luật áp dụng, thời hạn báo trước). Câu hỏi bằng tiếng Anh do giảng viên viết lại từ tên nhãn của CUAD, không phải câu hỏi gốc của CUAD.
- `scripts/prepare_data.py` (chạy `python -m scripts.prepare_data`) là script giảng viên chạy để tạo lại `data/cuad-mau.json` từ CUAD_v1.zip (Zenodo 4595826); học viên không cần chạy.
- So sánh điểm giữa các chunk chỉ là xấp xỉ (mỗi chunk chạy riêng, điểm không cùng thang đo). Đó cũng là một điểm yếu của cách cắt chunk.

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

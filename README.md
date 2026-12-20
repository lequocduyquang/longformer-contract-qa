# Đáp án: app hỏi đáp hợp đồng thật với Longformer

> **Nhánh `main` = nhánh `develop` với 5 TODO đã được điền.** So sánh hai nhánh (`git diff develop main`) sẽ thấy đúng phần thân của 5 hàm, không có gì khác ngoài README này. Nếu bạn đang làm bài, hãy ở nhánh `develop`.

Bạn nhận một app đã dựng sẵn khung (giao diện, nạp model, đọc dữ liệu). **Phần lõi bị bỏ trống: 5 TODO.** Điền xong, app chạy được và bạn vào thử nghiệm ngay xem Longformer có thật sự hơn cắt chunk 512 hay không.

Dữ liệu: hợp đồng thật của bộ CUAD (CC BY 4.0, The Atticus Project), mỗi câu hỏi có đáp án chuẩn do luật sư gán nhãn. Model chỉ hiểu **tiếng Anh**.

## Cách làm

1. `pip install -r requirements.txt -r requirements-dev.txt`
2. `pytest`: lúc đầu **nhiều test báo lỗi**, đó là bình thường (test viết trước, code điền sau).
3. Mở `longformer_qa/qa.py`, điền 5 TODO theo thứ tự, chạy lại `pytest` sau mỗi TODO cho tới khi xanh hết.
4. **Chạy app và thử nghiệm**: `python main.py` (lần đầu tải model khoảng 600 MB, dạng safetensors an toàn) (Colab: `python main.py --share`). Phần hiển thị, chấm đúng/sai và đo cả bộ hợp đồng đã làm sẵn, bạn chỉ cần điền lõi là app chạy.
5. Làm bảng "Thử nghiệm" ở dưới, ghi vào phần "Nhận xét của bạn".

## 5 TODO (cả 5 nằm trong `longformer_qa/qa.py`)

| # | Hàm | Test | Ý chính |
|---|---|---|---|
| 1 | `create_question_global_mask` | `tests/test_qa.py` | Global attention cho câu hỏi (giống bài 02, TODO 4) |
| 2 | `find_best_span` | `tests/test_qa.py` | Chọn đoạn đáp án: đầu <= cuối < đầu + 30, chỉ trong phần hợp đồng |
| 3 | `has_answer` | `tests/test_qa.py` | Luật "không có đáp án" của SQuAD v2 |
| 4 | `encode_windows` | `tests/test_qa.py` | Chia hợp đồng thành cửa sổ: chỗ Longformer 4096 khác chunk 512 |
| 5 | `run_window` | `tests/test_qa.py` | Chạy model trên một cửa sổ, truyền `global_attention_mask` |

Thứ tự: 1 → 2 → 3 → 4 → 5. Khi cả 5 xong, `answer_question` (cho sẵn) ghép chúng lại và app chạy được.

## Thử nghiệm khi app đã chạy

Chọn hợp đồng bất kỳ, thử các việc sau và ghi lại điều bạn thấy:

1. Hỏi "Which law governs this contract?". Nhìn **bản đồ cửa sổ**: Longformer mấy lần chạy, chunk mấy lần chạy? Vạch đỏ (model chọn) có trùng vạch xanh lá (đáp án chuẩn) không?
2. Hỏi lần lượt cả 8 câu hỏi mẫu của một hợp đồng. Câu nào Longformer đúng mà chunk sai, câu nào ngược lại, câu nào cả hai cùng đúng?
3. Kéo slider overlap của chunk về 0 rồi hỏi lại. Có câu nào đổi từ đúng sang sai không? Đáp án lúc đó nằm ở đâu so với chỗ chunk bị cắt?
4. Tự gõ một câu hỏi **không có đáp án** trong hợp đồng (ví dụ "What is the tenant's favourite colour?"). Model có nói "không tìm thấy" không?
5. Đổi sang hợp đồng khác, lặp lại việc 2. Kết quả có giống nhau không?

## Câu hỏi nghĩ thêm (ghi vài dòng)

1. Vì sao câu hỏi phải là token **global**? Nếu bỏ global (TODO 1 trả toàn 0) thì điểm đáp án đổi thế nào?
2. Khi chunk 512, mỗi chunk chạy riêng và code lấy **điểm "không có" nhỏ nhất** giữa các chunk (xem `answer_question`). Điều đó làm chế độ chunk dễ trả lời hơn hay khó hơn Longformer? Thử đổi `threshold` của `has_answer`.
3. Longformer đọc một lượt, nhưng hợp đồng dài hơn 4096 token thì sao? Làm sao biết?

## Mở rộng (tuỳ chọn, nếu còn thời gian)

- Chạy `python -m scripts.evaluate_all` để có bảng chính xác trên cả bộ hợp đồng (nên dùng Colab T4). Phần đo này đã làm sẵn.
- Thêm slider ngưỡng "không có đáp án" vào `ui.py` và truyền xuống `has_answer`.
- Viết `ui_fastapi.py`: cùng `answer_question` nhưng trả JSON qua FastAPI; lõi không phải sửa.

## Nhận xét của bạn

(Ghi kết quả các việc thử nghiệm và trả lời các câu hỏi nghĩ thêm ở đây.)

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

## Xử lý lỗi thường gặp

**`403 Forbidden` khi tải model (`cas-server.xethub.hf.co`, `OSError: Can't load the model ...`)**

Mạng đang chặn tên miền tải trọng số của Hugging Face (hay gặp khi bật VPN hoặc dùng mạng công ty). Thử lần lượt:

1. Tắt VPN hoặc đổi sang mạng khác (điện thoại phát wifi), rồi chạy lại.
2. Chạy trên Google Colab (không bị chặn).
3. Tải model ở một máy có mạng thoáng, rồi copy thư mục sang máy của bạn:

```
python -c "from huggingface_hub import snapshot_download; snapshot_download('mrm8488/longformer-base-4096-finetuned-squadv2', local_dir='model-longformer', allow_patterns=['*.json', '*.txt', 'pytorch_model.bin'])"
LONGFORMER_MODEL=./model-longformer python main.py      # Windows PowerShell: $env:LONGFORMER_MODEL="./model-longformer"; python main.py
```

Chạy `pytest` không cần tải trọng số, nên vẫn chạy được khi bị chặn (chỉ cần tải tokenizer nhỏ).

**`UnpicklingError: Cannot use weights_only=True with a checkpoint that is not in the zipfile format`**

Nhánh `main` của model trên Hugging Face chỉ có `pytorch_model.bin` lưu bằng định dạng pickle cũ; PyTorch mới từ chối đọc vì file pickle có thể chứa mã độc. Code đã ghim sang bản **safetensors** do bot chính thức của Hugging Face (SFconvertbot) tạo (xem `HUB_REVISION` trong `longformer_qa/config.py`), nên lỗi này thường không còn xuất hiện. Nếu bạn vẫn gặp (ví dụ trỏ `LONGFORMER_MODEL` tới một thư mục chỉ có `pytorch_model.bin`), đổi sang safetensors một lần:

```
python -m scripts.convert_model      # đổi sang safetensors, lưu vào model-longformer/
python main.py                        # tự dùng thư mục model-longformer/
```

Lưu ý bảo mật: bước đổi này đọc file pickle bằng `weights_only=False`, tức chấp nhận rủi ro chạy mã trong file đó. Chỉ làm với model bạn tin tưởng, và nên chạy trên Google Colab.

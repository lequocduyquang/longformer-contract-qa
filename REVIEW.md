# Review của giảng viên: app hỏi đáp hợp đồng với Longformer

Người review: Claude, ngày 20/12/2026, đọc toàn bộ code và chạy test + gọi thử các endpoint Gradio bằng model ngẫu nhiên. **Chưa chạy với trọng số thật** (tải trọng số Hugging Face bị 403 trên máy soạn bài).

## Đã sửa trong bản đáp án

1. **Rò rỉ bộ nhớ ở `draw_map`**: mỗi lần hỏi tạo một figure matplotlib mà không đóng, app chạy lâu sẽ phình RAM. Đã thêm `plt.close(fig)` trước khi trả về.
2. **Luật "không có đáp án" nằm lẫn trong `answer_question`**: tách thành `has_answer(best_score, null_score, threshold)` để test được và để học viên thử ngưỡng.
3. **Thiếu số đo tổng hợp**: app chỉ cho xem từng câu, dễ rút ra kết luận từ một ví dụ. Thêm `token_f1`, `evaluate_dataset` và `scripts/evaluate_all.py` để có bảng so sánh Longformer với chunk trên cả 64 câu.
4. **Test mỏng**: chỉ có test cấu trúc. Thêm test đơn vị cho từng hàm nhỏ (mặt nạ global, chọn đoạn đáp án, ngưỡng, tô đáp án, chấm đúng/sai, F1).

## Đã kiểm

- 16 test đạt (model ngẫu nhiên, chỉ kiểm cấu trúc và logic, không kiểm chất lượng đáp án).
- Gọi thật `/ask` và `/pick_contract` qua `gradio_client`: trả đúng 6 đầu ra (thông tin, tóm tắt, văn bản tô, tóm tắt, văn bản tô, hình); câu hỏi rỗng báo lỗi tiếng Việt như mong muốn.

## Điểm yếu còn lại (chưa sửa, dùng làm câu hỏi cho học viên)

1. **`is_correct` quá dễ dãi**: chỉ cần chạm đáp án chuẩn. Đoạn dài 30 token bao trùm đáp án vẫn "đúng". `token_f1` khắt khe hơn nên hai số có thể chênh nhiều.
2. **Thiên lệch ở chế độ chunk**: điểm "không có" lấy **nhỏ nhất** giữa các chunk, trong khi điểm đáp án lấy **lớn nhất**. Càng nhiều chunk càng dễ "tìm ra" đáp án (kể cả sai), nên chunk có thể bị phạt hoặc được lợi không công bằng so với Longformer. Điểm giữa các chunk cũng không cùng thang đo.
3. **Mẫu nhỏ và không ngẫu nhiên**: 8 hợp đồng, 8 loại câu hỏi ngắn, chọn rải đều theo tên. Không đại diện cho mọi hợp đồng, nhất là điều khoản dài (giới hạn trách nhiệm, không cạnh tranh).
4. **Giới hạn đáp án 30 token** làm một số nhãn dài của CUAD (các bên, luật áp dụng) bị cắt.
5. **Chưa có trọng số thật**: không biết Longformer thắng, hòa hay thua chunk. Giảng viên cần chạy `python -m scripts.evaluate_all` trên Colab T4 trước giờ học và sửa mục C2b của kịch bản theo kết quả thật.
6. **Giao diện chưa mở bằng trình duyệt thật**, chỉ gọi API.
7. **Phụ thuộc không ghim phiên bản** (`requirements.txt` không có số phiên bản): có thể vỡ khi thư viện cập nhật. Đã chạy được với gradio 6.34, transformers 5.27.1, torch 2.16.
8. **Không có CI, logging, type hint.** Chưa cần cho bài học.

# Chạy lại và demo

Python 3.11. Mở terminal tại thư mục gốc repo. Thư viện thực tế được ghi trong `evidence/environment.json` sau khi chạy.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/detect_rank.py
python scripts/evaluate.py
python scripts/validate_submission.py
```

Hai bước đầu cần tải nhãn COCO (~253 MB), 180 ảnh và trọng số (~5.6 MB). Bước evaluate lấy tên tác giả Flickr cho ba ảnh minh họa.
Ảnh gốc, trọng số và cache được lưu cục bộ trong `data/`, `models/`, `.cache/`. Các ảnh minh họa đã ghi công nằm trong `evidence/examples/`.
Nguồn tải S3 là bucket `images.cocodataset.org` được dùng bởi COCO; sử dụng HTTPS với xác minh chứng chỉ bật.

Nếu repo đã có kết quả khóa, `prepare_data.py` và `detect_rank.py` sẽ dừng để tránh vô tình thay đổi thí nghiệm sau khi xem nhãn.
Muốn chạy lại toàn bộ, dùng một bản sao mới và di chuyển các file kết quả cũ sang nơi lưu trữ trước; không xóa hay ghi đè kết quả đã nộp.
Các file kết quả do hai bước đầu tạo: manifest, metadata, data_receipt, baseline_selection, proposed_selection, predictions, proposed_ranking, environment, selection_lock.

Demo ngắn không cần tải dữ liệu hoặc chạy lại mô hình:

```powershell
python scripts/validate_submission.py
```

Lệnh này xác minh bảng chọn, số liệu và hash khóa từ kết quả đã lưu. Đây là kiểm tra tái tính toán, không phải demo suy luận trực tiếp.
Demo xác minh GT (cần cache nhãn/ảnh và mạng Flickr): `python scripts/evaluate.py`.

Khi demo, trình bày cấu hình, kiểm tra kết quả và giải thích một ca proposed chọn sai.

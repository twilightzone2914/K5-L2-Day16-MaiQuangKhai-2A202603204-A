# Chạy lại và demo

Python 3.11. Mở terminal tại thư mục gốc repo. Thư viện thực tế được ghi trong `evidence/environment.json` sau khi chạy.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/prepare_data.py --rights-checked-by "Nguyễn Gia Huy"
python scripts/detect_rank.py
python scripts/evaluate.py
python scripts/demo.py --sample-id coco-000000356387
python scripts/validate_submission.py
```

V2 tuyển ảnh COCO có ít nhất một nhãn person hợp lệ, loại 180 ảnh tham chiếu và ảnh gần trùng; giữ 20 dev + 160 pool. Nhãn person dùng để xác định kho có người, không dùng kích thước người hoặc lỗi detector để tuyển ảnh. Danh sách ID và dHash loại trừ nằm trong `config/excluded_images.json` và phải đi cùng mã nguồn.

Hai bước đầu cần tải nhãn COCO (~253 MB), 180 ảnh và trọng số (~5.6 MB) nếu chưa có cache. Bước evaluate lấy tên tác giả Flickr cho ba ảnh minh họa.
Ảnh gốc, trọng số và cache được lưu cục bộ trong `data/`, `models/`, `.cache/`. Các ảnh minh họa đã ghi công nằm trong `evidence/examples/`.
Nguồn tải S3 là bucket `images.cocodataset.org` được dùng bởi COCO; sử dụng HTTPS với xác minh chứng chỉ bật.

Nếu repo đã có kết quả khóa, `prepare_data.py` và `detect_rank.py` sẽ dừng để tránh vô tình thay đổi thí nghiệm sau khi xem nhãn.
Muốn chạy lại toàn bộ, dùng một bản sao mới và di chuyển các file kết quả cũ sang nơi lưu trữ trước; không xóa hay ghi đè kết quả đã nộp.
Các file kết quả do hai bước đầu tạo: manifest, metadata, data_receipt, baseline_selection, proposed_selection, predictions, proposed_ranking, environment, selection_lock. Cấu hình V2 đã được đăng ký tại `evidence/protocol_registration.json`; evaluator kiểm hash khóa rồi mới xác minh bbox, lập `population_audit.json` và `rights_audit.json`.

Demo ngắn không cần tải dữ liệu hoặc chạy lại mô hình:

```powershell
python scripts/validate_submission.py
```

Lệnh này xác minh bảng chọn, số liệu và hash khóa từ kết quả đã lưu. Đây là kiểm tra tái tính toán, không phải demo suy luận trực tiếp.
Demo xác minh GT (cần cache nhãn/ảnh và mạng Flickr): `python scripts/evaluate.py`.

Khi demo, trình bày cấu hình, kiểm tra kết quả và giải thích một ca proposed chọn sai.

Demo suy luận trực tiếp trên một ảnh đã chọn:

```powershell
python scripts/demo.py --sample-id coco-000000356387
```

Lệnh chạy YOLO11n với cấu hình cố định và đối chiếu dự đoán mới với dự đoán đã lưu. Ảnh đối chiếu nằm trong `output/demo/`, kết quả và thời điểm chạy ghi tại `evidence/demo.json`. Dữ liệu thí nghiệm đã khóa được giữ nguyên.

## Đối chiếu nhãn và dự đoán

```powershell
python scripts/build_review.py
Start-Process .\data\review_v2\review.html
```

Trang xem hoạt động cục bộ, dùng ảnh, nhãn COCO và dự đoán đã lưu. Mỗi ảnh có ba cột: ảnh gốc, nhãn COCO và dự đoán YOLO. Các bản đối chiếu dạng JPG được lưu trong `data/review_v2/annotated/`.

Chọn mức phóng 200% hoặc 400%, bấm mã G/P để xem vùng chi tiết và đối chiếu từng bbox. Đỏ là GT nhỏ không khớp; xanh lá là GT nhỏ đã khớp; xám là GT person khác; xanh dương là dự đoán YOLO. Bộ lọc bbox cần chú ý là tín hiệu hình học, không tự kết luận annotation sai.

V2 có 39 ảnh riêng biệt: hai danh sách K=20 trùng một ảnh. Nhập người kiểm tra, kết luận, chất lượng nhãn và ghi chú cho từng ảnh. Trang `review_huy.html` chứa 20 ảnh của Huy, `review_khai.html` chứa 19 ảnh của Khải theo `evidence/review_assignments.csv`. Trang chung có bộ lọc theo người. Nút **Xuất đánh giá CSV** tạo `review_huy.csv`, `review_khai.csv` hoặc `review_39.csv`; CSV có mã thí nghiệm để đối chiếu kết quả. Bộ lọc lỗi/nhãn không thu hẹp danh sách xuất của người phụ trách. Nhận xét lưu riêng với kết quả tự động và không sửa nhãn COCO, dự đoán hoặc danh sách đã khóa.

Gói cục bộ `handoff/day16-a-v2/REVIEW_HUY_20_ANH.zip` và `handoff/day16-a-v2/REVIEW_KHAI_19_ANH.zip` chứa trang review, ảnh gốc, ảnh đối chiếu và bảng nguồn ảnh. Giải nén toàn bộ rồi mở `review.html` để kiểm tra trên máy khác.

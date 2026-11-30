# Day 16 · Đề A · Tìm thêm ảnh có người nhỏ bị bỏ sót

**Thí nghiệm V2, ngày 30/11/2026:** baseline **6/20 (30%)**, proposed **13/20 (65%)**, chênh **+35 điểm phần trăm** theo đối sánh nhãn COCO.

**Mã nhóm:** `2A202603215-2A202603204`. Thành viên: **Nguyễn Gia Huy — 2A202603215**, **Mai Quang Khải — 2A202603204**.

Xem [phân công](TEAM.md), [cách chạy](docs/CHAY_LAI.md), [phương pháp](docs/PHUONG_PHAP.md).

### Vấn đề và nghiên cứu

Mục tiêu là ưu tiên ảnh chứa người nhỏ bị detector bỏ sót trong một kho ảnh đã biết có người. Hai cách chọn cùng K=20 để so sánh tỷ lệ ảnh có lỗi tìm được.

Người nhỏ được định nghĩa bằng bbox COCO person có chiều rộng dương, **0 < chiều cao <32 pixel trên ảnh gốc**, `iscrowd=0`. Một ảnh có lỗi nếu ít nhất một bbox nhỏ hợp lệ không khớp dự đoán toàn ảnh ở IoU >=0.50. Mỗi ảnh chỉ đếm một lần. Định nghĩa này dùng chiều cao bbox, không đồng nhất với COCO AP-small theo diện tích; bbox phần người nhìn thấy có thể nhỏ do che khuất hoặc bị cắt ở biên.

Giả thuyết: suy luận theo ô phóng lớn vùng người nhỏ khi đưa vào detector; các dự đoán theo ô chưa khớp dự đoán toàn ảnh giúp ưu tiên ảnh có lỗi.

Tài liệu tham khảo:

- [Akyon et al., 2022 — Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection](https://arxiv.org/abs/2202.06934): ý tưởng suy luận theo mảnh ảnh để hỗ trợ vật thể nhỏ.
- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11) và [Predict](https://docs.ultralytics.com/modes/predict): cấu hình mô hình và tọa độ bbox đầu ra.

Proposed lấy cảm hứng từ suy luận theo ô, không triển khai toàn bộ SAHI. Chạy bốn ô 60% chiều rộng và chiều cao, đổi tọa độ về ảnh gốc, gộp NMS IoU=0.50. Điểm là tổng confidence của các dự đoán người theo ô cao dưới 32 px, có IoU <0.50 với mọi dự đoán toàn ảnh. Xếp giảm dần, hòa điểm theo sample_id tăng dần; lấy 20 ảnh đầu. Mô hình, ngưỡng và cách xếp hạng được cố định trước khi chạy.

### Dữ liệu và quyền sử dụng

Dùng COCO val2017, chỉ ảnh có metadata **CC BY 2.0** và ít nhất một annotation person không phải crowd, bbox có chiều rộng và chiều cao dương. Nhãn person chỉ dùng ở bước tuyển kho theo sự hiện diện của người; kích thước người, dự đoán detector và lỗi bỏ sót không tham gia lọc kho. Đây là kho được tuyển theo nhãn có người, không phải kho hoàn toàn chưa biết nội dung.

Loại các ảnh đã dùng trong quá trình phát triển theo **180 ID và dHash cố định** tại [excluded_images.json](config/excluded_images.json), cùng các ảnh gần trùng có khoảng cách dHash <=6 bit. Còn **388 ảnh** đủ điều kiện trước lấy mẫu. Shuffle danh sách ID với seed **202603215**, lấy **20 dev + 160 pool**, loại ảnh gần trùng giữa các mẫu giữ lại. Lần chạy không gặp ảnh gần trùng cần loại. Dev dùng kiểm tra pipeline, không tìm siêu tham số; không huấn luyện thêm.

Kiểm kê sau khi khóa lựa chọn: dev **20/20 ảnh có nhãn người**, pool **160/160 ảnh có nhãn người**. Trong pool có **36/160 ảnh có bbox người nhỏ** theo ngưỡng đã chốt; số này không được dùng để tuyển kho hay chỉnh phương pháp. Minh chứng: [data_receipt.json](evidence/data_receipt.json), [population_audit.json](evidence/population_audit.json), [manifest](data_manifest.csv).

Dev/pool không trùng ID và được khử ảnh gần trùng. Nguồn không cung cấp mã cảnh/phiên thu phù hợp, nên manifest ghi group_id=unknown và chưa bảo đảm độc lập theo cảnh.

Nguồn: [COCO download](https://cocodataset.org/#download), [điều khoản COCO](https://cocodataset.org/dataset/termsofuse.htm). Nhãn COCO theo CC BY 4.0; quyền ảnh thuộc tác giả Flickr. Giấy phép ảnh được kiểm tra theo metadata, ghi nguồn, ngày truy cập và checksum trong manifest. Tên tác giả và trang gốc của ba minh họa được đối chiếu qua Flickr oEmbed, ghi tại [ATTRIBUTION.md](evidence/ATTRIBUTION.md). Thay đổi ảnh: thêm bbox, phóng ảnh và chú thích. Ảnh gốc, nhãn đầy đủ và trọng số lưu cục bộ; bài nộp dùng ba minh họa có ghi công.

Người phụ trách kiểm tra nguồn và quyền sử dụng: **Nguyễn Gia Huy**, ngày **30/11/2026**. Phương thức: đối chiếu giấy phép theo metadata COCO cho 180 ảnh, kiểm tra thông tin tác giả và nguồn Flickr của ba minh họa. Kết quả ở [rights_audit.json](evidence/rights_audit.json).

Ultralytics và YOLO11n dùng lựa chọn AGPL-3.0; xem [thông báo giấy phép](docs/THIRD_PARTY_NOTICES.md) và LICENSE.

### Cài đặt và chạy lại

Môi trường: Python 3.11.9, torch 2.15.0 CPU, torchvision 0.29.2, ultralytics 8.4.215, numpy 2.3.3, Pillow 11.3.0, requests 2.32.5. Phiên bản và SHA256 trọng số ở [environment.json](evidence/environment.json).

Detector toàn ảnh: YOLO11n pretrained COCO, imgsz=640, rect=False, confidence=0.30, NMS IoU=0.70, person, max_det=300, CPU FP32 bốn luồng. IoU xác minh=0.50 khác ngưỡng NMS. Suy luận 180 ảnh, trong đó 160 ảnh chạy thêm bốn ô: **60.2 giây**, chưa tính tải dữ liệu.

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/detect_rank.py
python scripts/evaluate.py
python scripts/demo.py --sample-id coco-000000356387
python scripts/build_review.py
python scripts/validate_submission.py
```

Chuỗi chạy đầy đủ dùng cho một bản sao thí nghiệm mới; hai script đầu từ chối ghi đè khi đã có khóa. Xem [CHAY_LAI.md](docs/CHAY_LAI.md). Demo kiểm tra kết quả hiện có: `python scripts/validate_submission.py`.

Cấu hình được đăng ký trước bước chọn mẫu và suy luận ở [protocol_registration.json](evidence/protocol_registration.json). [selection_lock.json](evidence/selection_lock.json) lưu hai danh sách, thời điểm và SHA256 chín file cấu hình/dữ liệu/dự đoán. Evaluator kiểm hash trước khi đọc nhãn bbox để xác minh. Nhãn không được truyền cho script xếp hạng. Khóa kiểm tính toàn vẹn file, không kiểm soát quyền truy cập nhãn bằng hệ điều hành.

### Đối chứng và kết quả

Baseline lấy ngẫu nhiên không hoàn lại, seed **16**. Proposed dùng điểm bất đồng toàn ảnh/theo ô. Cùng pool 160 ảnh có người, cùng K=20, cùng detector và quy tắc xác minh.

Sau khi khóa danh sách, ghép một-một tất cả GT person hợp lệ, không phải crowd, với dự đoán toàn ảnh theo IoU giảm dần, ngưỡng >=0.50. Một dự đoán không giải thích hai người. Ảnh dương tính nếu có ít nhất một GT nhỏ chưa được ghép.

| Phương pháp | Ảnh có lỗi theo COCO / ảnh chọn | Tỷ lệ |
| --- | --- | --- |
| baseline | 6/20 | 30% |
| proposed | 13/20 | 65% |

Chênh lệch: **+35 điểm phần trăm**, tương ứng thêm **7 ảnh có lỗi** với cùng ngân sách 20 ảnh. Hai danh sách trùng **1 ảnh**, tổng cộng **39 ảnh riêng biệt**; mẫu số mỗi cách vẫn là 20. Minh chứng: [selected.csv](evidence/selected.csv), [metrics.json](evidence/metrics.json), [verification.json](evidence/verification.json), [xếp hạng](evidence/proposed_ranking.csv).

| Minh họa | Lỗi theo đối sánh COCO | Bbox GT nhỏ không khớp |
| --- | --- | --- |
| [coco-000000356387](evidence/examples/01-coco-000000356387.jpg) | true | 9 |
| [coco-000000063047](evidence/examples/02-coco-000000063047.jpg) | false | 0 |
| [coco-000000007281](evidence/examples/03-coco-000000007281.jpg) | true | 3 |

Khung đỏ = GT nhỏ không khớp, xanh lá = GT nhỏ đã khớp, xanh lơ = dự đoán YOLO. Số bbox không khớp không tương đương số người đã kiểm chứng bằng quan sát. Một nguồn Flickr không trả được ghi công đã được bỏ qua khi chọn minh họa; danh sách chọn để đánh giá giữ nguyên, log ở [example_metadata.json](evidence/example_metadata.json).

### Phân tích lỗi và bước tiếp theo

Ca proposed chọn nhưng không có lỗi mục tiêu theo nhãn: **coco-000000063047**, điểm **2.251043**, **3 ứng viên theo ô**. COCO có **6 GT person**, không có GT cao dưới 32 px. Các ứng viên theo ô chưa đủ chứng minh một người nhỏ thực sự bị bỏ sót; bất đồng có thể đến từ phát hiện sai, bbox chỉ bao một phần người hoặc nhãn chưa đầy đủ. Proposed có **7/20 ảnh âm tính** theo quy tắc chốt.

Giới hạn: bbox nhỏ có thể do người bị che khuất/cắt ở biên; nhãn COCO có thể thiếu, lệch hoặc gộp vùng; IoU nhạy với sai lệch ở bbox nhỏ; loại crowd và giới hạn 300 dự đoán; khử gần trùng chưa bảo đảm tách theo cảnh; chỉ một seed và một pool được tuyển theo giấy phép. Kết quả hiện là đối sánh tự động theo COCO, chưa chứng minh ý nghĩa thống kê hay hiệu quả tổng quát.

Phân tích bổ sung: đối chiếu trực quan toàn bộ 39 ảnh đã chọn, ghi ca nhãn bất thường và kết luận khó xác định, tổng hợp riêng với kết quả tự động. Nếu thay tiêu chí xác minh, ghi thành một phân tích mới áp dụng nhất quán cho cả hai cách, giữ kết quả đã chốt. Có thể kiểm tra nhiều seed baseline hoặc nhiều pool ở thí nghiệm tiếp theo.

### Demo và đóng góp

| Thành viên | Phần phụ trách |
| --- | --- |
| Nguyễn Gia Huy — 2A202603215 | Tuyển dữ liệu V2, manifest, baseline, xác minh, kết quả, minh họa, báo cáo và review ảnh |
| Mai Quang Khải — 2A202603204 | Detector, proposed, cấu hình, hướng dẫn chạy và review ảnh |

Kiểm tra kỹ thuật: unit test ghép một-một/ranh giới chiều cao/IoU/ảnh không người, validator kiểm CSV và số liệu, audit pool có người và không trùng danh sách loại trừ. Kết quả kiểm tra ở [validation.json](evidence/validation.json).

Demo suy luận V2: **30/11/2026 18:28 (UTC+7)**, chạy `python scripts/demo.py --sample-id coco-000000356387`. YOLO11n trả về **4 dự đoán person**, khớp dự đoán đã lưu theo đối sánh một-một IoU >=0.999 và chênh confidence <=0.001. Kết quả `passed`, thời gian suy luận 10.297 giây. Log tại [demo.json](evidence/demo.json); ảnh đối chiếu cục bộ ở `output/demo/`.

Ca chọn sai minh họa: `coco-000000063047` có người nhưng không có GT person cao dưới 32 px; proposed vẫn cho điểm cao do ba ứng viên theo ô. Đây là ca bất đồng không chuyển thành lỗi mục tiêu theo nhãn chuẩn. Khi trình bày, Huy giải thích dữ liệu và tỷ lệ 6/20 so với 13/20; Khải giải thích chuyển tọa độ ô, NMS và xếp hạng. Trang review bổ sung ở `data/review_v2/review.html`; phân công ở [TEAM.md](TEAM.md).

# Phương pháp: bất đồng giữa toàn ảnh và bốn ô

Tài liệu tham khảo: [SAHI — Akyon et al., 2022](https://arxiv.org/abs/2202.06934), [tài liệu YOLO11](https://docs.ultralytics.com/models/yolo11), [predict](https://docs.ultralytics.com/modes/predict).

SAHI nghiên cứu suy luận theo các mảnh ảnh để hỗ trợ vật thể nhỏ. Bài lab này mượn ý tưởng chia ô để **xếp hạng ảnh cần kiểm tra**; không triển khai toàn bộ SAHI và không huấn luyện thêm.

## Detector đang được khảo sát

YOLO11n pretrained COCO, toàn ảnh, `imgsz=640`, `conf=0.30`, NMS IoU=0.70, `rect=False`, chỉ person, tối đa 300 dự đoán, CPU FP32.
Tất cả cấu hình cụ thể nằm trong `config/protocol.json`; SHA256 trọng số ghi ở `evidence/environment.json`.
Ngưỡng NMS IoU 0.70 khác ngưỡng xác minh IoU 0.50.

## Kho ứng viên V2

Tuyển COCO val2017 theo giấy phép CC BY 2.0 và sự hiện diện của ít nhất một annotation person không phải crowd, bbox có chiều rộng/cao dương. Áp dụng danh sách loại trừ 180 ID và dHash tại `config/excluded_images.json`. Lấy 20 dev + 160 pool bằng seed cố định. Kích thước người và lỗi bỏ sót không tham gia tuyển kho; bbox chi tiết không được đưa vào script xếp hạng.

## Điểm ưu tiên

1. Chạy cùng detector trên toàn ảnh.
2. Cắt bốn ô: trái-trên, phải-trên, trái-dưới, phải-dưới. Mỗi ô chiếm 60% chiều rộng và chiều cao; hai ô kề chồng nhau 20% kích thước ảnh (1/3 kích thước ô).
3. Mỗi ô được đưa vào detector ở `imgsz=640`; chuyển tọa độ dự đoán về ảnh gốc bằng cộng offset, không nhân lại tỷ lệ vì Ultralytics đã trả tọa độ theo ảnh đầu vào.
4. Gộp dự đoán từ các ô bằng NMS IoU 0.50 để tránh đếm trùng.
5. Giữ người có chiều cao dự đoán trên ảnh gốc dưới 32 px và không khớp bất kỳ dự đoán toàn ảnh nào ở IoU >=0.50.
6. Điểm ảnh là tổng confidence của các ứng viên còn lại. Xếp điểm giảm dần; hòa điểm thì `sample_id` tăng dần. Lấy 20 ảnh đầu.

Không đọc nhãn pool khi tính điểm. Dự đoán theo ô chỉ là tín hiệu chọn ảnh, không phải bằng chứng có lỗi thật.

## Xác minh

Đọc nhãn COCO sau khi lưu khóa hai danh sách. Bỏ `iscrowd=1`, giữ person có bbox hợp lệ.
Ghép một-một giữa tất cả GT person và dự đoán toàn ảnh, ưu tiên IoU cao nhất, ngưỡng 0.50.
Ảnh dương tính nếu có ít nhất một GT person cao `0 < h <32 px` trên ảnh gốc chưa được ghép.
Chiều cao được tính trước resize, không dùng diện tích mask và không đánh đồng với định nghĩa COCO AP-small.

## Giới hạn

- Dự đoán theo ô có thể sai hoặc cắt mất người ở biên; điểm cao có thể không phải lỗi thật.
- Người cực nhỏ có thể bị cả hai chế độ bỏ sót, khiến proposed không ưu tiên được.
- CC BY và tập nhỏ là điều kiện của thí nghiệm này, không đại diện mọi ảnh COCO hay ảnh thực tế.
- Dev chỉ dùng để kiểm tra pipeline chạy được; phương pháp được định trước, chưa tìm siêu tham số.
- Ảnh đã khử trùng/gần trùng bằng dHash, nhưng COCO không cung cấp scene/session ID; chưa bảo đảm độc lập theo cảnh.
- Xác minh bằng nhãn có sẵn, chưa phải kiểm tra thủ công. Không chứng minh ý nghĩa thống kê với một seed và K=20.

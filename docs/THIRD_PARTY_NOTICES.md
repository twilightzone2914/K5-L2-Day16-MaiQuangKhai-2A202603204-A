# Nguồn và giấy phép bên thứ ba

- COCO val2017 annotations: COCO Consortium, CC BY 4.0, [điều khoản](https://cocodataset.org/dataset/termsofuse.htm).
- Ảnh COCO: quyền thuộc tác giả Flickr. Chỉ dùng license id=4 (CC BY 2.0) theo metadata. Tên tác giả/trang gốc của ảnh minh họa ở `evidence/ATTRIBUTION.md`. Không áp dụng giấy phép nhãn cho ảnh.
- Ultralytics và YOLO11n: sử dụng theo lựa chọn AGPL-3.0, [nguồn chính thức và LICENSE](https://github.com/ultralytics/ultralytics), [thông tin YOLO11](https://docs.ultralytics.com/models/yolo11). Trọng số được tải riêng khi chạy.
- Code mới của bài lab có thể chia sẻ theo AGPL-3.0 để phù hợp lựa chọn dùng Ultralytics; bản giấy phép đầy đủ ở `LICENSE`. Giấy phép này không thay thế giấy phép dữ liệu hoặc phần mềm bên thứ ba.
- PyTorch/TorchVision, NumPy, Pillow, Requests và tzdata giữ giấy phép của từng dự án; không đóng gói lại thư viện trong repo này.
- Ý tưởng chia ô tham khảo Akyon et al., [SAHI, 2022](https://arxiv.org/abs/2202.06934). Không sao chép hoặc phân phối mã SAHI trong bài.

Giấy phép ảnh được kiểm tra tự động theo metadata COCO. Tên tác giả và trang gốc của ba ảnh minh họa được đối chiếu qua Flickr oEmbed.

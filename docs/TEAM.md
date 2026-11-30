# Thành viên và phân công

- Nguyễn Gia Huy — 2A202603215: dữ liệu, manifest, baseline, xác minh theo nhãn, kết quả, minh họa, tổng hợp README.
- Mai Quang Khải — 2A202603204: detector, xếp hạng proposed, cấu hình và hướng dẫn chạy.

## Thứ tự

1. Chốt `config/protocol.json` trước khi xem kết quả pool.
2. Chuẩn bị 20 ảnh dev, 160 ảnh pool, chỉ lấy giấy phép CC BY 2.0 theo metadata COCO; lọc ảnh trùng/gần trùng.
3. Chạy detector toàn ảnh và bốn ô chồng lấn. Không học hoặc chỉnh tham số từ nhãn pool.
4. Lưu baseline và proposed, K=20 mỗi cách, cùng kho; ghi hash khóa danh sách.
5. Sau khi khóa, đối chiếu nhãn COCO; không coi dự đoán theo ô là nhãn thật.
6. Tính tỷ lệ theo ảnh, minh họa >=3 ảnh, phân tích ít nhất một giới hạn.
7. Demo quy trình, giải thích kết quả và phân tích một ca chọn sai.

## Phân chia file

Huy: `.gitignore`, `.gitattributes`, `docs/TEAM.md`, `scripts/prepare_data.py`, `scripts/evaluate.py`, `scripts/validate_submission.py`, `scripts/package_handoff.py`, tests, manifest, minh họa, baseline/xác minh/metrics và báo cáo README.

Anh Khải: `config/protocol.json`, `requirements.txt`, `LICENSE`, `scripts/common.py`, `scripts/detect_rank.py`, `docs/PHUONG_PHAP.md`, `docs/CHAY_LAI.md`, `docs/THIRD_PARTY_NOTICES.md`, `submission.json` và các evidence do detector tạo: environment, predictions, proposed_ranking, proposed_selection, selection_lock.

Các script dùng chung `scripts/common.py` và cấu hình `config/protocol.json`.

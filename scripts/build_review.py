"""Build local visual comparisons of selected images, COCO labels and YOLO predictions."""
from __future__ import annotations

import csv
import json
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import ROOT, coco_box, digest, read_json

COLORS = {"missed": "#df303c", "matched": "#16844d", "other": "#6b7788", "prediction": "#0086c3", "crowd": "#985bc4"}
REVIEWERS = {
    "huy": {"name": "Nguyễn Gia Huy", "student_id": "2A202603215"},
    "khai": {"name": "Mai Quang Khải", "student_id": "2A202603204"},
}


def review_assignments(ids):
    path = ROOT / "evidence/review_assignments.csv"
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    else:
        rows = []
        for index, sid in enumerate(sorted(ids)):
            key = ["huy", "khai"][index % 2]
            rows.append({"sample_id": sid, "reviewer_key": key, "reviewer": REVIEWERS[key]["name"],
                         "student_id": REVIEWERS[key]["student_id"]})
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["sample_id", "reviewer_key", "reviewer", "student_id"])
            writer.writeheader()
            writer.writerows(rows)
    if len(rows) != len(ids) or {row["sample_id"] for row in rows} != set(ids):
        raise ValueError("Review assignments must cover each selected image exactly once.")
    for reviewer_index, (key, person) in enumerate(REVIEWERS.items()):
        assigned = [row for row in rows if row["reviewer_key"] == key]
        expected = (len(ids) + 1 - reviewer_index) // 2
        if len(assigned) != expected or any(row["reviewer"] != person["name"] or row["student_id"] != person["student_id"] for row in assigned):
            raise ValueError(f"Invalid review assignment for {key}")
    return {row["sample_id"]: row for row in rows}


def review_page(template, payload):
    encoded = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    return (template.replace("__REVIEW_DATA__", encoded)
            .replace("__REVIEW_COUNT__", str(len(payload["images"])))
            .replace("__REVIEW_EXPERIMENT__", payload["experiment_id"]))


def package_reviewer(key, payload, template, metadata, out):
    count = len(payload["images"])
    handoff_root = ROOT / "handoff" / payload["experiment_id"]
    bundle = handoff_root / f"review_{key}_{count}"
    bundle.mkdir(parents=True, exist_ok=True)
    copies, sources = [], []
    for item in payload["images"]:
        im = metadata[item["sample_id"]]
        copy = dict(item)
        copy["original"] = f"originals/{im['file_name']}"
        for src, relative in [(ROOT / im["path"], copy["original"]), (out / item["comparison"], item["comparison"])]:
            target = bundle / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
        copies.append(copy)
        sources.append({"sample_id": item["sample_id"], "coco_url": im["coco_url"],
                        "flickr_url": im["flickr_url"], "license_url": "https://creativecommons.org/licenses/by/2.0/"})
    page_payload = {**payload, "images": copies}
    (bundle / "review.html").write_text(review_page(template, page_payload), encoding="utf-8")
    for filename, rows in [("sources.csv", sources), ("assignments.csv", [item["assignment"] for item in copies])]:
        with (bundle / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (bundle / "HUONG_DAN.txt").write_text(
        f"Người kiểm tra: {REVIEWERS[key]['name']} - {REVIEWERS[key]['student_id']}\n"
        "Mở review.html bằng Chrome hoặc Edge sau khi giải nén toàn bộ thư mục.\n"
        "Xem từng ảnh, chọn kết luận và nhận xét chất lượng nhãn, ghi chú các bbox cần xem lại.\n"
        f"Dùng nút Xuất đánh giá CSV để lưu review_{key}.csv.\n"
        "Nguồn ảnh và giấy phép được ghi trong sources.csv.\n", encoding="utf-8")
    names = ["review.html", "sources.csv", "assignments.csv", "HUONG_DAN.txt"]
    names += [item["original"] for item in copies] + [item["comparison"] for item in copies]
    archive = handoff_root / f"REVIEW_{key.upper()}_{count}_ANH.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(bundle / name, name)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or len(z.namelist()) != 4 + 2 * count:
            raise ValueError(f"Invalid review bundle: {archive}")
    return archive


def font(size):
    for filename in ["C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(filename).exists():
            return ImageFont.truetype(filename, size)
    return ImageFont.load_default()


def label(draw, point, text, color, image_size):
    face = font(20)
    bounds = draw.textbbox((0, 0), text, font=face)
    width, height = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 7
    x = max(0, min(point[0], image_size[0] - width))
    y = max(0, min(point[1] - height, image_size[1] - height))
    draw.rectangle((x, y, x + width, y + height), fill=color)
    draw.text((x + 4, y + 1 - bounds[1]), text, fill="white", font=face)


def draw_comparison(original, item, path):
    scale = 2
    width, height = original.width * scale, original.height * scale
    images = [original.resize((width, height), Image.Resampling.LANCZOS) for _ in range(3)]
    gt_draw, pred_draw = ImageDraw.Draw(images[1]), ImageDraw.Draw(images[2])
    # Draw large GT first so small target boxes remain visible.
    for ann in sorted(item["gt"], key=lambda a: a["small"]):
        if ann["crowd"]:
            continue
        color = COLORS["missed"] if ann["small"] and not ann["matched"] else COLORS["matched"] if ann["small"] else COLORS["other"]
        box = [value * scale for value in ann["box"]]
        gt_draw.rectangle(box, outline=color, width=3 if ann["small"] else 2)
        for poly in ann["polygons"] if ann["small"] else []:
            points = [(poly[i] * scale, poly[i + 1] * scale) for i in range(0, len(poly), 2)]
            if len(points) > 2:
                gt_draw.line(points + [points[0]], fill=color, width=2)
        if ann["small"]:
            label(gt_draw, (box[0], box[1]), ann["tag"], color, (width, height))
    for pred in item["predictions"]:
        box = [value * scale for value in pred["box"]]
        pred_draw.rectangle(box, outline=COLORS["prediction"], width=3)
        label(pred_draw, (box[0], box[1]), f"{pred['tag']} {pred['confidence']:.2f}", COLORS["prediction"], (width, height))
    gap, head, foot = 18, 80, 92
    canvas = Image.new("RGB", (width * 3 + gap * 4, height + head + foot), "#f2f5fa")
    draw = ImageDraw.Draw(canvas)
    for col, (image, heading) in enumerate(zip(images, ["ẢNH GỐC", "NHÃN COCO", "DỰ ĐOÁN YOLO11n"])):
        left = gap + col * (width + gap)
        draw.text((left, 12), heading, font=font(28), fill="#18334f")
        draw.text((left, 47), item["sample_id"], font=font(19), fill="#52647a")
        canvas.paste(image, (left, head))
    draw.text((gap, head + height + 13), "COCO: đỏ = GT nhỏ không khớp; xanh lá = GT nhỏ đã khớp; xám = GT person khác. YOLO: xanh dương = dự đoán.", font=font(20), fill="#18334f")
    note = item.get("footer_note", "G/P là mã đối chiếu trong trang review. Chiều cao nhỏ <32 px trên ảnh gốc. Màu đỏ biểu thị kết quả tự động theo COCO.")
    draw.text((gap, head + height + 45), note, font=font(20), fill="#52647a")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=93, subsampling=0)


def main():
    cfg = read_json(ROOT / "config/protocol.json")
    lock_path = ROOT / "evidence/selection_lock.json"
    lock = read_json(lock_path)
    for name, expected in lock["sha256"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Locked input changed: {name}")
    verification = read_json(ROOT / "evidence/verification.json")
    if verification["selection_lock_sha256"] != digest(lock_path):
        raise ValueError("Verification references a different selection lock.")
    metadata = {row["sample_id"]: row for row in read_json(ROOT / "evidence/image_metadata.json")["images"]}
    predictions = read_json(ROOT / "evidence/predictions.json")
    with (ROOT / "evidence/selected.csv").open(encoding="utf-8", newline="") as stream:
        selected = list(csv.DictReader(stream))
    ids = sorted({row["sample_id"] for row in selected})
    if set(ids) != set(lock["baseline"] + lock["proposed"]):
        raise ValueError("Selected image IDs differ from locked lists.")
    assignments = review_assignments(ids)
    raw = read_json(ROOT / ".cache/coco/instances_val2017.json")
    by_image = {}
    for ann in raw["annotations"]:
        if ann["category_id"] == 1 and ann["bbox"][2] > 0 and ann["bbox"][3] > 0:
            by_image.setdefault(ann["image_id"], []).append(ann)
    out = ROOT / cfg.get("review_output_dir", "data/review")
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for sid in ids:
        im, record = metadata[sid], verification["images"][sid]
        source = ROOT / im["path"]
        if digest(source) != im["sha256"]:
            raise ValueError(f"Image checksum mismatch: {sid}")
        matches = {m["annotation_id"]: m for m in record["matches"]}
        gt = []
        for index, ann in enumerate(sorted(by_image.get(im["id"], []), key=lambda a: a["id"]), 1):
            box = coco_box(ann)
            crowd = bool(ann.get("iscrowd", 0))
            small = not crowd and 0 < ann["bbox"][3] < cfg["small_height_px"]
            polygons = ann["segmentation"] if isinstance(ann.get("segmentation"), list) else []
            flags = []
            if small and ann["bbox"][2] / ann["bbox"][3] > 5:
                flags.append("Bbox rất dẹt (rộng/cao >5), cần xem hình dạng và polygon.")
            if box[0] < 0 or box[1] < 0 or box[2] > im["width"] + 1 or box[3] > im["height"] + 1:
                flags.append("Bbox vượt biên ảnh.")
            match = matches.get(ann["id"])
            gt.append({"id": ann["id"], "tag": f"G{index}", "box": box, "height": ann["bbox"][3],
                       "small": small, "crowd": crowd, "matched": match is not None,
                       "prediction_tag": f"P{match['prediction_index'] + 1}" if match else None,
                       "iou": match["iou"] if match else None, "polygons": polygons, "flags": flags})
        item = {"sample_id": sid, "file_name": im["file_name"], "width": im["width"], "height": im["height"],
                "original": f"../images/{im['file_name']}", "gt": gt,
                "auto_verified": record["verified"], "assignment": assignments[sid],
                "methods": [{"name": row["method"], "rank": int(row["rank"])} for row in selected if row["sample_id"] == sid],
                "predictions": [{**p, "tag": f"P{i + 1}"} for i, p in enumerate(predictions[sid]["full"])],
                "comparison": f"annotated/{im['file_name']}"}
        with Image.open(source) as image:
            draw_comparison(image.convert("RGB"), item, out / item["comparison"])
        items.append(item)
    storage_basis = {"experiment_id": cfg["experiment_id"], "ids": ids,
                     "predictions_sha256": digest(ROOT / "evidence/predictions.json"), "verification": verification["images"]}
    storage_key = "day16-review-" + hashlib.sha256(json.dumps(storage_basis, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    aliases = []
    previous_page = out / "review.html"
    if previous_page.exists():
        match = re.search(r"const DATA=(.*?);\s*const \$", previous_page.read_text(encoding="utf-8"), re.S)
        if match:
            previous = json.loads(match.group(1))
            if previous.get("experiment_id") == cfg["experiment_id"] and {im["sample_id"] for im in previous["images"]} == set(ids):
                aliases = [previous.get("storage_key", "day16-review-" + previous["lock_sha256"])] + previous.get("storage_aliases", [])
    payload = {"experiment_id": cfg["experiment_id"], "storage_key": storage_key,
               "storage_aliases": sorted(set(aliases) - {storage_key}),
               "lock_sha256": digest(lock_path), "confidence": cfg["confidence"], "iou": cfg["verification_iou"],
               "small_height": cfg["small_height_px"], "images": items, "reviewers": REVIEWERS, "default_assignee": "all"}
    template = (ROOT / "scripts/review_template.html").read_text(encoding="utf-8")
    (out / "review.html").write_text(review_page(template, payload), encoding="utf-8")
    for key in REVIEWERS:
        assigned = [item for item in items if item["assignment"]["reviewer_key"] == key]
        personal = {**payload, "images": assigned, "reviewers": {key: REVIEWERS[key]}, "default_assignee": key}
        (out / f"review_{key}.html").write_text(review_page(template, personal), encoding="utf-8")
        print(f"{len(assigned)} images for {key}: {package_reviewer(key, personal, template, metadata, out)}")
    assert len(items) == len(ids) and all((out / item["comparison"]).is_file() for item in items)
    print(f"Built {len(items)} annotated comparisons: {out / 'annotated'}")
    print(f"Review page: {out / 'review.html'}")


if __name__ == "__main__":
    main()

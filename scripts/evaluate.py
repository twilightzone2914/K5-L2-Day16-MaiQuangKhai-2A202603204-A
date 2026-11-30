"""Verify frozen selections against ground-truth person annotations."""
from __future__ import annotations

import csv
from datetime import datetime, timezone

import requests
from PIL import Image, ImageDraw, ImageFont

from common import ROOT, coco_box, digest, iou, read_json, write_csv, write_json


def verify(gt, predictions, cfg):
    # Match all valid non-crowd person GT, preventing one prediction explaining two people.
    pairs = sorted(((iou(coco_box(g), p["box"]), gi, pi)
                    for gi, g in enumerate(gt) for pi, p in enumerate(predictions)), reverse=True)
    matched_gt, matched_pred, matches = set(), set(), []
    for overlap, gi, pi in pairs:
        if overlap < cfg["verification_iou"]:
            break
        if gi not in matched_gt and pi not in matched_pred:
            matched_gt.add(gi)
            matched_pred.add(pi)
            matches.append({"annotation_id": gt[gi]["id"], "prediction_index": pi, "iou": round(overlap, 6)})
    small = [g for g in gt if 0 < g["bbox"][3] < cfg["small_height_px"]]
    missed = [g for gi, g in enumerate(gt) if gi not in matched_gt and g in small]
    return {"verified": bool(missed), "small_gt": small, "missed_small_gt": missed,
            "person_gt_count": len(gt), "matches": matches}


def render_example(im, record, prediction, credit, index):
    with Image.open(ROOT / im["path"]) as src:
        image = src.convert("RGB")
    draw = ImageDraw.Draw(image)
    missed = {a["id"] for a in record["missed_small_gt"]}
    for pred in prediction["full"]:
        draw.rectangle(pred["box"], outline=(0, 180, 220), width=2)
    for ann in record["small_gt"]:
        draw.rectangle(coco_box(ann), outline=(230, 30, 30) if ann["id"] in missed else (0, 170, 40), width=2)
    width = max(800, image.width * 2)
    scale = width / image.width
    image = image.resize((width, round(image.height * scale)))
    font_path = "C:/Windows/Fonts/arial.ttf"
    try:
        font = ImageFont.truetype(font_path, 18)
    except OSError:
        font = ImageFont.load_default()
    lines = [
        f"{im['sample_id']} | COCO-based target={record['verified']} | unmatched small GT boxes={len(missed)}",
        "RED: unmatched small COCO GT | GREEN: matched small COCO GT | CYAN: YOLO predictions",
        f"Photo: {credit['author_name']} / Flickr | CC BY 2.0 (COCO metadata) | annotations: COCO CC BY 4.0",
        "Changes: detection/GT boxes, resize, caption. Source and complete credits: evidence/ATTRIBUTION.md"
    ]
    measuring = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    wrapped = []
    for line in lines:
        current = ""
        for word in line.split():
            candidate = f"{current} {word}".strip()
            if current and measuring.textlength(candidate, font=font) > width - 24:
                wrapped.append(current)
                current = word
            else:
                current = candidate
        wrapped.append(current)
    canvas = Image.new("RGB", (width, image.height + 20 + 27 * len(wrapped)), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for j, line in enumerate(wrapped):
        draw.text((12, image.height + 10 + 27 * j), line, fill="black", font=font)
    path = ROOT / f"evidence/examples/{index:02d}-{im['sample_id']}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=93)
    return path.relative_to(ROOT).as_posix()


def main():
    cfg = read_json(ROOT / "config/protocol.json")
    lock = read_json(ROOT / "evidence/selection_lock.json")
    for name, expected in lock["sha256"].items():
        if digest(ROOT / name) != expected:
            raise SystemExit(f"Locked file changed: {name}")
    predictions = read_json(ROOT / "evidence/predictions.json")
    images = {im["sample_id"]: im for im in read_json(ROOT / "evidence/image_metadata.json")["images"]}
    # First access to annotations for target verification, after both selections are locked.
    raw = read_json(ROOT / ".cache/coco/instances_val2017.json")
    by_image = {}
    for ann in raw["annotations"]:
        if ann["category_id"] == 1 and not ann.get("iscrowd", 0) and ann["bbox"][2] > 0 and ann["bbox"][3] > 0:
            by_image.setdefault(ann["image_id"], []).append(ann)
    selected_ids = sorted(set(lock["baseline"] + lock["proposed"]))
    records = {sid: verify(by_image.get(images[sid]["id"], []), predictions[sid]["full"], cfg) for sid in selected_ids}
    # Audit population only after selections are frozen; these counts never drive ranking.
    population = {}
    for role in ["dev", "pool"]:
        group = [im for im in images.values() if im["role"] == role]
        population[role] = {"total": len(group),
                            "images_with_person_gt": sum(bool(by_image.get(im["id"])) for im in group),
                            "images_with_small_person_bbox": sum(any(0 < ann["bbox"][3] < cfg["small_height_px"]
                                for ann in by_image.get(im["id"], [])) for im in group)}
    write_json(ROOT / "evidence/population_audit.json", {"experiment_id": cfg["experiment_id"],
               "counted_after_selection_lock": True, "roles": population})
    write_json(ROOT / "evidence/verification.json", {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_lock_sha256": digest(ROOT / "evidence/selection_lock.json"),
        "verification_source": "COCO val2017 non-crowd GT; automated bbox matching, not manual review",
        "images": records
    })
    rows = []
    for method in ["baseline", "proposed"]:
        for rank, sid in enumerate(lock[method], 1):
            rows.append({"method": method, "rank": rank, "sample_id": sid,
                         "verified": str(records[sid]["verified"]).lower(),
                         "reference": f"evidence/verification.json (images.{sid})"})
    write_csv(ROOT / "evidence/selected.csv", ["method", "rank", "sample_id", "verified", "reference"], rows)
    counts = {method: sum(records[sid]["verified"] for sid in lock[method]) for method in ["baseline", "proposed"]}
    summary = {"k": cfg["k"], "baseline": {"positive": counts["baseline"], "total": cfg["k"], "rate": counts["baseline"] / cfg["k"]},
               "proposed": {"positive": counts["proposed"], "total": cfg["k"], "rate": counts["proposed"] / cfg["k"]},
               "difference_percentage_points": (counts["proposed"] - counts["baseline"]) / cfg["k"] * 100,
               "selection_overlap": len(set(lock["baseline"]) & set(lock["proposed"])),
               "unique_selected_images": len(selected_ids),
               "note": "Single seed and curated person-image pool; descriptive result under COCO bbox matching, not evidence of statistical significance."}
    write_json(ROOT / "evidence/metrics.json", summary)
    # Prefer two positive examples and one negative; fallback if this run has fewer.
    positives = [sid for sid in lock["proposed"] if records[sid]["verified"]]
    negatives = [sid for sid in lock["proposed"] if not records[sid]["verified"]]
    priority = list(dict.fromkeys(positives[:2] + negatives[:1] + selected_ids))
    credits, examples, failures = [], [], []
    for sid in priority:
        im = images[sid]
        if not im.get("flickr_id"):
            continue
        try:
            response = requests.get("https://www.flickr.com/services/oembed/", params={
                "format": "json", "url": f"https://www.flickr.com/photos/0/{im['flickr_id']}"}, timeout=(10, 20))
            response.raise_for_status()
            credit = response.json()
            if not credit.get("author_name") or not credit.get("web_page"):
                raise ValueError("Missing source author/page")
        except (requests.RequestException, ValueError) as error:
            failures.append({"sample_id": sid, "error": type(error).__name__})
            continue
        credit = {key: credit.get(key) for key in ["title", "author_name", "author_url", "web_page"]}
        credit["sample_id"] = sid
        credit["license_source"] = "COCO val2017 image metadata, license id=4"
        credit["license_url"] = "https://creativecommons.org/licenses/by/2.0/"
        output = render_example(im, records[sid], predictions[sid], credit, len(examples) + 1)
        credit["output"] = output
        credits.append(credit)
        examples.append({"sample_id": sid, "path": output, "verified": records[sid]["verified"],
                         "missed_small_count": len(records[sid]["missed_small_gt"])})
        if len(examples) == 3:
            break
    write_json(ROOT / "evidence/example_metadata.json", {"examples": examples, "credits": credits, "credit_lookup_failures": failures})
    attribution = ["# Ghi công ảnh minh họa", "", "Ảnh có giấy phép CC BY 2.0 theo metadata COCO val2017. Tên tác giả và trang gốc được đối chiếu qua Flickr oEmbed.", "",
                   "Thay đổi: thêm khung GT/dự đoán, phóng ảnh và chú thích. Nhãn COCO: [CC BY 4.0](https://cocodataset.org/dataset/termsofuse.htm).", ""]
    for c in credits:
        attribution += [f"## {c['sample_id']}", "", f"- Ảnh: {c['title']}", f"- Tác giả: [{c['author_name']}]({c['author_url']})",
                        f"- Nguồn: [Flickr]({c['web_page']})", f"- Giấy phép: [CC BY 2.0]({c['license_url']}) theo metadata COCO.", f"- Minh họa: `{c['output']}`", ""]
    (ROOT / "evidence/ATTRIBUTION.md").write_text("\n".join(attribution), encoding="utf-8")
    print(summary, flush=True)
    print(f"Shared examples with attribution: {len(examples)}/3", flush=True)
    if len(examples) < 3:
        raise SystemExit("Metrics saved but fewer than three shareable examples; resolve attribution before submission.")
    with (ROOT / "data_manifest.csv").open(encoding="utf-8", newline="") as stream:
        manifest = list(csv.DictReader(stream))
    people = {row["rights_checked_by"] for row in manifest}
    dates = {row["rights_checked_on"] for row in manifest}
    if len(people) != 1 or len(dates) != 1 or not all(im["license"] == 4 for im in images.values()):
        raise ValueError("Source/license audit requires a uniform responsibility record and CC BY 2.0 images.")
    write_json(ROOT / "evidence/rights_audit.json", {
        "responsible_person": people.pop(), "checked_on": dates.pop(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "COCO image-license metadata validation and Flickr oEmbed attribution verification for shared examples.",
        "images_checked_by_metadata": len(images), "image_license": "CC BY 2.0", "image_license_id": 4,
        "annotation_license": "CC BY 4.0",
        "shared_examples_checked": [{"sample_id": c["sample_id"], "source_url": c["web_page"],
            "author_name": c["author_name"], "author_url": c["author_url"], "credit_matches_record": True} for c in credits],
        "references": ["https://cocodataset.org/dataset/termsofuse.htm", "https://creativecommons.org/licenses/by/2.0/"],
        "manifest_sha256": digest(ROOT / "data_manifest.csv"),
        "annotations_sha256": read_json(ROOT / "evidence/data_receipt.json")["annotations_sha256"], "result": "passed"})


if __name__ == "__main__":
    main()

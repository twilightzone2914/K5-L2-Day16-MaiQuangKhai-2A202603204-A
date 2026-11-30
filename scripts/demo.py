"""Replay detector inference on one selected image without changing the experiment."""
from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone

from common import ROOT, coco_box, digest, download, iou, read_json, write_json

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
from PIL import Image
import torch
from ultralytics import YOLO

from build_review import draw_comparison


def main():
    parser = argparse.ArgumentParser(description="Replay YOLO inference on one image from the fixed selection.")
    parser.add_argument("--sample-id", default="coco-000000356387")
    args = parser.parse_args()
    cfg = read_json(ROOT / "config/protocol.json")
    lock = read_json(ROOT / "evidence/selection_lock.json")
    if args.sample_id not in set(lock["baseline"] + lock["proposed"]):
        raise SystemExit("Choose an image from the locked baseline/proposed selections.")
    for name, expected in lock["sha256"].items():
        if digest(ROOT / name) != expected:
            raise SystemExit(f"Locked input changed: {name}")
    metadata = {im["sample_id"]: im for im in read_json(ROOT / "evidence/image_metadata.json")["images"]}
    im = metadata[args.sample_id]
    image_path = ROOT / im["path"]
    download(cfg["image_base_url"] + im["file_name"], image_path)
    weights = ROOT / "models" / cfg["model"]
    download(cfg["weights_url"], weights)
    if digest(image_path) != im["sha256"]:
        raise SystemExit("Image checksum differs from the experiment.")
    if digest(weights) != read_json(ROOT / "evidence/environment.json")["weights_sha256"]:
        raise SystemExit("Model checkpoint differs from the experiment.")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(16)
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    model = YOLO(str(weights))
    start = time.perf_counter()
    result = model.predict(image, imgsz=cfg["imgsz"], conf=cfg["confidence"], iou=cfg["nms_iou"],
                           classes=[0], max_det=300, device=cfg["device"], rect=False,
                           save=False, augment=False, verbose=False)[0]
    elapsed = time.perf_counter() - start
    predictions = [{"box": [round(float(v), 4) for v in box], "confidence": round(float(conf), 6), "tag": f"P{i+1}"}
                   for i, (box, conf) in enumerate(zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()))]
    saved = read_json(ROOT / "evidence/predictions.json")[args.sample_id]["full"]
    unused = set(range(len(saved)))
    for pred in predictions:
        candidates = [j for j in unused if iou(pred["box"], saved[j]["box"]) >= 0.999
                      and abs(pred["confidence"] - saved[j]["confidence"]) <= 0.001]
        if candidates:
            unused.remove(max(candidates, key=lambda j: iou(pred["box"], saved[j]["box"])))
    matched = len(predictions) == len(saved) and not unused
    verification = read_json(ROOT / "evidence/verification.json")["images"][args.sample_id]
    matches = {m["annotation_id"]: m for m in verification["matches"]}
    gt = []
    for index, ann in enumerate(verification["small_gt"], 1):
        gt.append({"tag": f"G{index}", "box": coco_box(ann), "small": True,
                   "matched": ann["id"] in matches, "crowd": False,
                   "polygons": ann["segmentation"] if isinstance(ann.get("segmentation"), list) else []})
    output = ROOT / "output/demo" / f"{args.sample_id}.jpg"
    draw_comparison(image, {"sample_id": args.sample_id, "gt": gt, "predictions": predictions,
                           "footer_note": "Demo: G/P là mã trong hình này; hiển thị GT nhỏ và dự đoán vừa chạy lại. Kết quả đánh giá gốc được giữ nguyên."}, output)
    report = {"experiment_id": cfg["experiment_id"], "run_at_utc": datetime.now(timezone.utc).isoformat(),
              "command": f"python scripts/demo.py --sample-id {args.sample_id}", "sample_id": args.sample_id,
              "result": "passed" if matched else "different_predictions", "device": cfg["device"],
              "full_image_predictions": len(predictions), "saved_predictions": len(saved),
              "saved_predictions_match": matched, "inference_seconds": round(elapsed, 3),
              "image_sha256": digest(image_path), "weights_sha256": digest(weights),
              "selection_lock_sha256": digest(ROOT / "evidence/selection_lock.json"),
              "output": output.relative_to(ROOT).as_posix(),
              "comparison_rule": "One-to-one IoU >=0.999 and confidence difference <=0.001 against saved predictions."}
    write_json(ROOT / "evidence/demo.json", report)
    print(report)
    if not matched:
        raise SystemExit("Replay differs from the saved predictions; inspect the demo report.")


if __name__ == "__main__":
    main()

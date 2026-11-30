"""Run person detection, rank tile-only disagreements and freeze selections."""
from __future__ import annotations

import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version

from common import ROOT, digest, download, iou, merged_nms, read_json, write_csv, write_json

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
from PIL import Image
from ultralytics import YOLO
import torch


def main():
    cfg = read_json(ROOT / "config/protocol.json")
    receipt = read_json(ROOT / "evidence/data_receipt.json")
    if receipt["config_sha256"] != digest(ROOT / "config/protocol.json"):
        raise SystemExit("Protocol changed after dataset preparation.")
    if (ROOT / "evidence/selection_lock.json").exists():
        raise SystemExit("Selection already locked; do not overwrite after seeing verification.")
    registration_path = ROOT / "evidence/protocol_registration.json"
    if registration_path.exists() and read_json(registration_path)["config_sha256"] != digest(ROOT / "config/protocol.json"):
        raise SystemExit("Protocol differs from the registered configuration.")
    metadata = read_json(ROOT / "evidence/image_metadata.json")
    weights = ROOT / "models" / cfg["model"]
    download(cfg["weights_url"], weights)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(16)
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = YOLO(str(weights))
    params = dict(imgsz=cfg["imgsz"], conf=cfg["confidence"], iou=cfg["nms_iou"],
                  classes=[0], max_det=300, device=cfg["device"], verbose=False, rect=False,
                  save=False, augment=False)

    def predict(image):
        result = model.predict(image, **params)[0]
        return [{"box": [round(float(v), 4) for v in box], "confidence": round(float(conf), 6)}
                for box, conf in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]

    predictions, ranks = {}, []
    start = time.perf_counter()
    for index, im in enumerate(metadata["images"], 1):
        with Image.open(ROOT / im["path"]) as original:
            image = original.convert("RGB")
        full = predict(image)
        record = {"full": full, "role": im["role"], "tiles": []}
        # dev is a smoke check only; no GT is read or parameter search performed.
        if im["role"] == "pool":
            w, h = image.size
            tw, th = round(w * cfg["tile_fraction"]), round(h * cfg["tile_fraction"])
            tile_boxes = []
            for left, top in [(0, 0), (w - tw, 0), (0, h - th), (w - tw, h - th)]:
                for box in predict(image.crop((left, top, left + tw, top + th))):
                    x1, y1, x2, y2 = box["box"]
                    tile_boxes.append({"box": [x1 + left, y1 + top, x2 + left, y2 + top], "confidence": box["confidence"]})
            merged = merged_nms(tile_boxes, cfg["tile_merge_iou"])
            suspects = [b for b in merged if 0 < b["box"][3] - b["box"][1] < cfg["small_height_px"]
                        and all(iou(b["box"], f["box"]) < cfg["verification_iou"] for f in full)]
            score = round(sum(b["confidence"] for b in suspects), 6)
            record.update(tiles=merged, suspects=suspects, score=score)
            ranks.append({"sample_id": im["sample_id"], "score": score, "suspect_count": len(suspects)})
        predictions[im["sample_id"]] = record
        if index % 10 == 0:
            print(f"Inference {index}/{len(metadata['images'])}; {time.perf_counter()-start:.1f}s", flush=True)
    ranks.sort(key=lambda r: (-r["score"], r["sample_id"]))
    write_csv(ROOT / "evidence/proposed_ranking.csv", ["sample_id", "score", "suspect_count"], ranks)
    write_json(ROOT / "evidence/predictions.json", predictions)
    proposed = [row["sample_id"] for row in ranks[:cfg["k"]]]
    baseline = read_json(ROOT / "evidence/baseline_selection.json")
    write_json(ROOT / "evidence/proposed_selection.json", proposed)
    write_json(ROOT / "evidence/environment.json", {
        "python": platform.python_version(), "platform": platform.platform(), "device": cfg["device"],
        "packages": {name: version(name) for name in ["torch", "torchvision", "ultralytics", "numpy", "Pillow", "requests"]},
        "weights_sha256": digest(weights), "inference_seconds": round(time.perf_counter() - start, 3),
        "note": "CPU FP32; four threads; no training or pool-label tuning."
    })
    files = ["config/protocol.json", "data_manifest.csv", "evidence/image_metadata.json", "evidence/data_receipt.json",
             "evidence/baseline_selection.json", "evidence/proposed_selection.json", "evidence/proposed_ranking.csv", "evidence/predictions.json"]
    if registration_path.exists():
        files.append("evidence/protocol_registration.json")
    write_json(ROOT / "evidence/selection_lock.json", {
        "locked_at_utc": datetime.now(timezone.utc).isoformat(), "baseline": baseline, "proposed": proposed,
        "sha256": {name: digest(ROOT / name) for name in files},
        "assertion": "No pool GT annotations loaded by this detector/ranking script. Both lists frozen before evaluator reads annotations."
    })
    print(f"Locked baseline={len(baseline)}, proposed={len(proposed)}. Ready for independent GT verification.", flush=True)


if __name__ == "__main__":
    main()

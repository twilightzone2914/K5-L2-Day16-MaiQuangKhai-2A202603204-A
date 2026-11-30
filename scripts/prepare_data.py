"""Prepare image metadata, dataset splits and a random baseline."""
from __future__ import annotations

import random
import re
import zipfile
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

from PIL import Image

from common import ROOT, digest, download, read_json, write_csv, write_json

MANIFEST_FIELDS = "sample_id,source_name,source_url,source_version,source_item_id,access_date,license_ref,rights_status,approved_use,rights_checked_on,rights_checked_by,share_allowed,transformations,checksum,role,group_id".split(",")


def dhash(path):
    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((9, 8)).getdata())
    return sum((pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))


def main():
    parser = argparse.ArgumentParser(description="Prepare the fixed image population and random baseline.")
    parser.add_argument("--rights-checked-by", default="Nguyễn Gia Huy", help="Person responsible for the source/license metadata check.")
    args = parser.parse_args()
    cfg = read_json(ROOT / "config/protocol.json")
    if (ROOT / "evidence/selection_lock.json").exists():
        raise SystemExit("Selection already locked. Use a new experiment directory instead of rewriting this run.")
    annotations = ROOT / ".cache/coco/instances_val2017.json"
    if not annotations.exists():
        archive = ROOT / ".cache/coco/annotations_trainval2017.zip"
        download(cfg["annotation_url"], archive)
        with zipfile.ZipFile(archive) as z, z.open("annotations/instances_val2017.json") as src:
            annotations.write_bytes(src.read())
    raw = read_json(annotations)
    licenses = {row["id"]: row for row in raw["licenses"]}
    # Person presence defines the curated population; bbox size and detector errors do not.
    person_ids = {ann["image_id"] for ann in raw["annotations"]
                  if ann["category_id"] == 1 and not ann.get("iscrowd", 0)
                  and ann["bbox"][2] > 0 and ann["bbox"][3] > 0} if cfg.get("require_person") else set()
    prior_path = ROOT / cfg["exclude_images_metadata"] if cfg.get("exclude_images_metadata") else None
    prior_images = read_json(prior_path)["images"] if prior_path else []
    prior_ids = {im["id"] for im in prior_images}
    prior_hashes = [int(im["dhash"], 16) for im in prior_images]
    eligible = sorted((im for im in raw["images"] if im["license"] in cfg["eligible_license_ids"]
                       and im["id"] not in prior_ids and (not cfg.get("require_person") or im["id"] in person_ids)),
                      key=lambda im: im["id"])
    del raw
    random.Random(cfg["sample_seed"]).shuffle(eligible)
    required = cfg["dev_size"] + cfg["pool_size"]

    def fetch(im):
        path = ROOT / "data/images" / im["file_name"]
        download(cfg["image_base_url"] + im["file_name"], path)
        with Image.open(path) as img:
            if img.size != (im["width"], im["height"]):
                raise ValueError(f"Wrong dimensions: {im['id']}")
            img.verify()
        return im, path, dhash(path)

    kept, hashes, excluded = [], [], []
    # Download in fixed-order batches; failed downloads abort rather than silently bias sampling.
    offset = 0
    while offset < len(eligible) and len(kept) < required:
        batch = eligible[offset:offset + max(required - len(kept), 8)]
        offset += len(batch)
        with ThreadPoolExecutor(max_workers=6) as executor:
            fetched = list(executor.map(fetch, batch))
        for im, path, image_hash in fetched:
            if any((image_hash ^ previous).bit_count() <= cfg["near_duplicate_hamming"] for previous in hashes + prior_hashes):
                excluded.append(im["id"])
                continue
            hashes.append(image_hash)
            im = dict(im)
            im["sample_id"] = f"coco-{im['id']:012d}"
            im["path"] = path.relative_to(ROOT).as_posix()
            im["sha256"] = digest(path)
            im["dhash"] = f"{image_hash:016x}"
            im["role"] = "dev" if len(kept) < cfg["dev_size"] else "pool"
            if cfg.get("require_person"):
                im["has_person_annotation"] = True
            match = re.search(r"/(\d+)_", im.get("flickr_url", ""))
            im["flickr_id"] = match.group(1) if match else None
            kept.append(im)
            if len(kept) == required:
                break
        if len(kept) == required:
            break
    if len(kept) != required:
        raise RuntimeError("Insufficient eligible non-duplicate images.")
    today = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).date().isoformat()
    rows = []
    for im in kept:
        lic = licenses[im["license"]]
        rows.append(dict(zip(MANIFEST_FIELDS, [
            im["sample_id"], "COCO / Flickr", im.get("flickr_url") or cfg["image_base_url"] + im["file_name"],
            "val2017", str(im["id"]), today, lic["url"], "allowed",
            "lab analysis; image redistribution requires attribution", today,
            args.rights_checked_by, "yes",
            "none; inference resize/tile only; overlays separately credited", im["sha256"], im["role"], "unknown"
        ])))
    write_csv(ROOT / "data_manifest.csv", MANIFEST_FIELDS, rows)
    write_json(ROOT / "evidence/image_metadata.json", {"images": kept, "licenses": list(licenses.values()), "excluded_near_duplicates": excluded})
    pool_ids = sorted(im["sample_id"] for im in kept if im["role"] == "pool")
    baseline = random.Random(cfg["baseline_seed"]).sample(pool_ids, cfg["k"])
    write_json(ROOT / "evidence/baseline_selection.json", baseline)
    write_json(ROOT / "evidence/data_receipt.json", {
        "config_sha256": digest(ROOT / "config/protocol.json"), "annotations_sha256": digest(annotations),
        "metadata_sha256": digest(ROOT / "evidence/image_metadata.json"), "dev_size": cfg["dev_size"],
        "pool_size": cfg["pool_size"], "eligible_metadata_count": len(eligible), "date": today,
        "population": "CC BY 2.0 images with at least one valid non-crowd person annotation" if cfg.get("require_person") else "CC BY 2.0 images",
        "excluded_reference_count": len(prior_ids),
        "excluded_reference_sha256": digest(prior_path) if prior_path else None,
        "split_limit": "Disjoint image IDs and dHash distance >6 across retained images. Source scene/session IDs unknown; scene independence is not guaranteed."
    })
    print(f"Prepared {cfg['dev_size']} dev + {cfg['pool_size']} pool; baseline K={cfg['k']}; excluded near duplicates={len(excluded)}", flush=True)


if __name__ == "__main__":
    main()

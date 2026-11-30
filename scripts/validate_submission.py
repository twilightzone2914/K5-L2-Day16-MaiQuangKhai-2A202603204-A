"""Offline validation of evidence, metrics, split and locked-file integrity."""
from __future__ import annotations

import csv
from collections import Counter

from common import ROOT, digest, read_json, write_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    cfg = read_json(ROOT / "config/protocol.json")
    submission = read_json(ROOT / "submission.json")
    report_text = (ROOT / "README.md").read_text(encoding="utf-8")
    required_sections = ["Vấn đề và nghiên cứu", "Dữ liệu và quyền sử dụng", "Cài đặt và chạy lại",
                         "Đối chứng và kết quả", "Phân tích lỗi và bước tiếp theo", "Demo và đóng góp"]
    check(len(report_text) > 1000 and all(f"### {section}" in report_text for section in required_sections),
          "README report missing or incomplete")
    check(submission["schema"] == "day16-codex-v1" and submission["track"] == "A", "Wrong schema or track")
    check(submission["status"] in {"partial", "completed"}, "Submission status must be partial or completed")
    check(submission["protocol"]["k"] == cfg["k"], "K mismatch")
    lock = read_json(ROOT / "evidence/selection_lock.json")
    for name, expected in lock["sha256"].items():
        check(digest(ROOT / name) == expected, f"Locked file was modified: {name}")
    with (ROOT / "data_manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    manifest = {row["sample_id"]: row for row in manifest_rows}
    check(len(manifest_rows) == len(manifest), "Duplicate manifest IDs")
    check(Counter(row["role"] for row in manifest_rows) == {"dev": cfg["dev_size"], "pool": cfg["pool_size"]}, "Wrong split sizes")
    check(all(row["rights_status"] == "allowed" for row in manifest_rows), "Unapproved image in experiment")
    metadata = read_json(ROOT / "evidence/image_metadata.json")["images"]
    check({row["sample_id"] for row in metadata} == set(manifest), "Metadata IDs differ from manifest")
    if cfg.get("require_person"):
        check(all(im.get("has_person_annotation") is True for im in metadata), "Non-person image in curated population")
        prior_path = ROOT / cfg["exclude_images_metadata"]
        prior = read_json(prior_path)["images"]
        receipt = read_json(ROOT / "evidence/data_receipt.json")
        check(receipt["excluded_reference_sha256"] == digest(prior_path), "Excluded reference metadata changed")
        check(not ({im["id"] for im in metadata} & {im["id"] for im in prior}), "Selected data contains an excluded reference ID")
        for im in metadata:
            check(all((int(im["dhash"], 16) ^ int(old["dhash"], 16)).bit_count() > cfg["near_duplicate_hamming"]
                      for old in prior), "Selected data contains a near duplicate of an excluded reference image")
        audit = read_json(ROOT / "evidence/population_audit.json")
        check(all(r["total"] == r["images_with_person_gt"] for r in audit["roles"].values()), "Population audit found non-person images")
    for i, a in enumerate(metadata):
        check(a["license"] in cfg["eligible_license_ids"], "Unexpected image license")
        for b in metadata[:i]:
            check((int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() > cfg["near_duplicate_hamming"], "Near duplicate across retained images")
    with (ROOT / "evidence/selected.csv").open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        check(reader.fieldnames == ["method", "rank", "sample_id", "verified", "reference"], "Selected CSV headers changed")
        selected = list(reader)
    check(len(selected) == 2 * cfg["k"], "Expected 2*K selected rows")
    verification = read_json(ROOT / "evidence/verification.json")
    check(verification["selection_lock_sha256"] == digest(ROOT / "evidence/selection_lock.json"), "Verification refers to another lock")
    metrics = read_json(ROOT / "evidence/metrics.json")
    for method in ["baseline", "proposed"]:
        rows = [row for row in selected if row["method"] == method]
        check([int(row["rank"]) for row in rows] == list(range(1, cfg["k"] + 1)), "Invalid ranks")
        check([row["sample_id"] for row in rows] == lock[method], "Selection differs from locked list")
        check(len({row["sample_id"] for row in rows}) == cfg["k"], "Repeated sample within method")
        for row in rows:
            sid = row["sample_id"]
            check(manifest[sid]["role"] == "pool", "Selected sample is not pool")
            check(row["verified"] in {"true", "false"}, "Invalid boolean")
            check(row["verified"] == str(verification["images"][sid]["verified"]).lower(), "Verified label differs from evidence")
            check(row["reference"].startswith("evidence/verification.json"), "Missing verification reference")
        positive = sum(row["verified"] == "true" for row in rows)
        check(metrics[method]["positive"] == positive and metrics[method]["total"] == cfg["k"], "Wrong counts")
        check(abs(metrics[method]["rate"] - positive / cfg["k"]) < 1e-9, "Wrong rate")
    diff = 100 * (metrics["proposed"]["rate"] - metrics["baseline"]["rate"])
    check(abs(metrics["difference_percentage_points"] - diff) < 1e-9, "Wrong percentage-point difference")
    examples = read_json(ROOT / "evidence/example_metadata.json")
    check(len(examples["examples"]) >= 3, "Need at least 3 shareable examples")
    for example in examples["examples"]:
        check((ROOT / example["path"]).is_file(), "Example file missing")
        check(example["sample_id"] in verification["images"], "Example not verified")
    check(len(examples["credits"]) == len(examples["examples"]), "Example attribution missing")
    if submission["status"] == "completed":
        rights = read_json(ROOT / "evidence/rights_audit.json")
        check(rights["result"] == "passed" and rights["images_checked_by_metadata"] == len(manifest), "Incomplete source/license audit")
        check(rights["manifest_sha256"] == digest(ROOT / "data_manifest.csv"), "Rights audit references another manifest")
        check(all(row["rights_checked_by"] == rights["responsible_person"] and row["rights_checked_on"] == rights["checked_on"]
                  for row in manifest_rows), "Source/license responsibility metadata differs from the audit")
        demo = read_json(ROOT / "evidence/demo.json")
        check(demo["result"] == "passed" and demo["saved_predictions_match"], "Detector demo did not reproduce saved predictions")
        check(demo["selection_lock_sha256"] == digest(ROOT / "evidence/selection_lock.json"), "Demo refers to another experiment lock")
    report = {"result": "passed", "manifest_rows": len(manifest), "selected_rows": len(selected),
              "examples": len(examples["examples"]), "locked_files": len(lock["sha256"]),
              "submission_status": submission["status"], "report_sections": len(required_sections),
              "scope": "CSV schema, dataset splits, locked-file integrity, metrics and report structure."}
    write_json(ROOT / "evidence/validation.json", report)
    print(report)


if __name__ == "__main__":
    main()

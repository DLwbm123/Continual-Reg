#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path


EXPECTED_IMAGES = {
    "OASIS": {"train": 290, "valid": 40, "test": 84},
    "AbdomenCTCT": {"train": 21, "valid": 3, "test": 6},
    "NLST": {"train": 294, "valid": 42, "test": 84},
    "AbdomenMRCT": {"train": 80, "valid": 9, "test": 16},
}

COMPANIONS = {
    "OASIS": ("labels", "masks"),
    "AbdomenCTCT": ("labels",),
    "NLST": ("masks", "keypoints"),
    "AbdomenMRCT": ("labels", "masks"),
}


def stem(path: Path) -> str:
    return path.name[:-7] if path.name.endswith(".nii.gz") else path.stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split-status", default="author_split_reconstructed_from_provider_case_boundaries")
    args = parser.parse_args()
    rows = []
    for task in ("OASIS", "AbdomenCTCT", "NLST", "AbdomenMRCT"):
        for split in ("train", "valid", "test"):
            image_dir = args.root / task / split / "images"
            images = sorted(image_dir.glob("*.nii.gz"))
            expected = EXPECTED_IMAGES[task][split]
            if len(images) != expected:
                raise SystemExit(f"{task}/{split}: expected {expected} images, found {len(images)}")
            for path in images:
                image_id = stem(path)
                case_id, modality = image_id.rsplit("_", 1)
                companions = {}
                for kind in COMPANIONS[task]:
                    suffix = ".csv" if kind == "keypoints" else ".nii.gz"
                    companion = args.root / task / split / kind / f"{image_id}{suffix}"
                    if not companion.is_file():
                        raise SystemExit(f"missing companion: {companion}")
                    companions[kind] = str(companion)
                rows.append({
                    "task": task, "split": split, "case_id": case_id,
                    "image_id": image_id, "modality": modality,
                    "image": str(path), "labels": companions.get("labels", ""),
                    "masks": companions.get("masks", ""),
                    "keypoints": companions.get("keypoints", ""),
                    "split_status": args.split_status,
                })
    image_keys = [(row["task"], row["image_id"]) for row in rows]
    if len(image_keys) != len(set(image_keys)):
        raise SystemExit("image leakage detected across splits")
    split_by_case = {}
    for row in rows:
        key = (row["task"], row["case_id"])
        split_by_case.setdefault(key, set()).add(row["split"])
    leaked = {key: value for key, value in split_by_case.items() if len(value) != 1}
    if leaked:
        raise SystemExit(f"case leakage detected across splits: {leaked}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"rows={len(rows)} leakage=0 companions=ok output={args.output}")


if __name__ == "__main__": main()

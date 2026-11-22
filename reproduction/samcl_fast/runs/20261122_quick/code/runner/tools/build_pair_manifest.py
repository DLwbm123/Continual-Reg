#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from omegaconf import OmegaConf

from core.datasets.continual3d import Continual3D


def provider_cfg(root: Path):
    return OmegaConf.create({
        "dataset": {"root": str(root), "dim": 3, "size_img": [112, 96, 112],
                    "one_sample_only": False, "normalization": "min-max", "intensity_aug": False},
        "model": {"tre": {"label_center": False}},
        "exp": {"mode": "train", "test": {"save_result": {"enable": False, "idx_sample": -1}}},
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for task in ("oasis", "ctct", "nlst", "mrct"):
        for split in ("train", "valid", "test"):
            dataset = Continual3D(provider_cfg(args.root), task=task, mode=split).dataset
            for index, pair in enumerate(dataset.data_pair_names):
                if len(pair) != 2:
                    raise SystemExit(f"invalid provider pair for {task}/{split}: {pair}")
                rows.append({"task": task, "split": split, "pair_index": index,
                             "fixed": str(pair[0]), "moving": str(pair[1]),
                             "provider_pair_count": len(dataset.data_pair_names)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"pairs={len(rows)} output={args.output}")


if __name__ == "__main__":
    main()

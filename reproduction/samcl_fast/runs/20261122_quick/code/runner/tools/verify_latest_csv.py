#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


TASKS = ("oasis", "ctct", "nlst", "mrct")


def last_values(path: Path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    values = {}
    for task in TASKS:
        matches = [row for row in rows if row["task"] == task]
        if not matches:
            raise ValueError(f"Missing {task} in {path}")
        values[task] = float(matches[-1]["value"])
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--latest", required=True, type=Path)
    parser.add_argument("--repeat-latest", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dice-atol", type=float, default=1e-4)
    parser.add_argument("--tre-atol-mm", type=float, default=1e-3)
    parser.add_argument("--repeat-atol", type=float, default=1e-9)
    args = parser.parse_args()
    original = last_values(args.original)
    latest = last_values(args.latest)
    comparisons = {
        task: {
            "original": original[task],
            "latest_checkpoint": latest[task],
            "absolute_difference": abs(original[task] - latest[task]),
            "tolerance": args.tre_atol_mm if task == "nlst" else args.dice_atol,
        }
        for task in TASKS
    }
    passed = all(item["absolute_difference"] <= item["tolerance"] for item in comparisons.values())
    repeat_comparisons = None
    if args.repeat_latest is not None:
        repeat = last_values(args.repeat_latest)
        repeat_comparisons = {
            task: {
                "latest_checkpoint": latest[task],
                "repeat_latest_checkpoint": repeat[task],
                "absolute_difference": abs(latest[task] - repeat[task]),
                "tolerance": args.repeat_atol,
            }
            for task in TASKS
        }
        passed = passed and all(item["absolute_difference"] <= item["tolerance"]
                                for item in repeat_comparisons.values())
    checkpoint = args.checkpoint.resolve(strict=True)
    report = {
        "status": "PASS" if passed else "FAIL",
        "dice_tolerance": args.dice_atol,
        "tre_tolerance_mm": args.tre_atol_mm,
        "checkpoint": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "formal_evaluation": str(args.latest.resolve()),
        "comparisons": comparisons,
    }
    if repeat_comparisons is not None:
        report["repeat_latest_evaluation"] = str(args.repeat_latest.resolve())
        report["repeat_tolerance"] = args.repeat_atol
        report["repeat_comparisons"] = repeat_comparisons
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    if not passed:
        raise SystemExit("Latest-checkpoint evaluation differs from the recorded final row")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from lib.samcl_runtime import (TASK_ORDER, TinyRegistrationNet, evaluate_all_tasks,
                               load_provider_batch, prepare_smoke_batch)
from lib.source_runtime import evaluate_source_payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Keep replay tensors on CPU while loading sequential checkpoints.  Only the
    # model state is copied to the evaluation GPU below; loading the complete
    # 5+ GiB replay payload onto CUDA would waste memory without affecting the
    # formal latest-checkpoint evaluation.
    payload = torch.load(str(args.checkpoint), map_location="cpu", mmap=True)
    runner = payload.get("resolved_config", {}).get("runner", {})
    if runner and not runner.get("synthetic", False):
        records = evaluate_source_payload(payload, Path(args.data_root), args.output, device)
        print(args.output)
        return
    model = TinyRegistrationNet().to(device)
    model.load_state_dict(payload["model"])
    batches = {task: prepare_smoke_batch(load_provider_batch(args.data_root, task, "test"), device)
               for task in TASK_ORDER}
    scores = evaluate_all_tasks(model, batches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["task", "metric", "value"])
        for task, value in scores.items():
            writer.writerow([task, "TRE_mm_negative" if task == "nlst" else "Dice", f"{value:.8f}"])
    print(args.output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from lib.samcl_runtime import RunConfig, run_training
from lib.source_runtime import run_source_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True, choices=("multitask", "mer", "samcl"))
    parser.add_argument("--budget", required=True, choices=("smoke", "quick", "full"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--physical-gpu", required=True, type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-global-step", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.split(",")[0] != str(args.physical_gpu):
        raise SystemExit(f"CUDA_VISIBLE_DEVICES={visible} disagrees with --physical-gpu={args.physical_gpu}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the configured remote smoke/training path")
    run_dir = args.run_dir or (args.output_root / args.method / args.budget /
                               f"manual_seed{args.seed}")
    config = RunConfig(method=args.method, budget=args.budget, data_root=args.data_root,
                       output_root=str(args.output_root), seed=args.seed,
                       input_size=(24, 24, 24) if args.synthetic else (112, 96, 112),
                       synthetic=args.synthetic)
    runtime = run_training if args.synthetic else run_source_training
    if args.synthetic and args.stop_after_global_step is not None:
        raise SystemExit("Execution segments are only supported by the real-data source runner")
    options = {} if args.synthetic else {"stop_after_global_step": args.stop_after_global_step}
    summary = runtime(config, run_dir.resolve(), torch.device("cuda:0"), args.resume, **options)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

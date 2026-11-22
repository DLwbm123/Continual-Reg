import json
import os
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from core.datasets.continual3d import Continual3D
from core.networks.LKUNet import LKUNet
from lib.samcl_runtime import RunConfig, TASK_ORDER
from lib.source_runtime import build_source_cfg, _model_for, StatefulBatchStream, _next_batch

original_forward = LKUNet.forward

def use_layout(layout):
    if layout == "contiguous":
        LKUNet.forward = original_forward
    else:
        def forward(self, x):
            return original_forward(self, x.contiguous(memory_format=torch.channels_last_3d))
        LKUNet.forward = forward

def probe(root, tasks):
    data = root/"data/processed"
    run = root/"runs/20261122_01"
    records = {}
    reference = {}
    for layout in ("contiguous","channels_last_3d"):
        use_layout(layout)
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        dev = torch.device("cuda:0")
        cfg = build_source_cfg(RunConfig("samcl","full",str(data),str(run.parent),input_size=(112,96,112)),dev,run)
        model = _model_for("samcl",cfg).to(dev)
        initial = model.net.get_params().detach().clone()
        first = True
        records[layout] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for task in tasks:
                i = TASK_ORDER.index(task)
                cfg.var.obj_operator.task_idx = i
                stream = StatefulBatchStream(Continual3D(cfg,task=task,mode="train"),4,42+i*1009)
                model.train()
                model.before_epoch("train")
                times = []
                for step in range(8):
                    start = time.monotonic()
                    batch = _next_batch(stream,dev,pool)
                    model.observe(batch)
                    loss = float(model.metrics["loss_final"])
                    torch.cuda.synchronize()
                    if not np.isfinite(loss):
                        raise ValueError("nonfinite calibration loss")
                    if step >= 3:
                        times.append(time.monotonic()-start)
                    if first:
                        delta = (model.net.get_params().detach()-initial).cpu()
                        if layout == "contiguous":
                            reference = {"delta":delta,"loss":loss}
                        else:
                            diff = float((delta-reference["delta"]).norm()/reference["delta"].norm().clamp_min(1e-12))
                            gap = abs(loss-reference["loss"])
                            records["parity"] = {"relative_update_error":diff,"loss_difference":gap,
                                                "passed":diff<0.02 and gap<1e-4+1e-3*abs(reference["loss"])}
                        first = False
                records[layout][task] = statistics.median(times)
                print(layout,task,records[layout][task],flush=True)
        del model,initial,batch
        torch.cuda.empty_cache()
    return records

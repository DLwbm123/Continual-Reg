from importlib import import_module
import csv
import json
import os
from pathlib import Path
import resource
import runpy
import shutil
import subprocess
import sys
import time

root = Path(os.environ["JOB_HOME"])
admin = root / "admin"
data = root / "data/processed"
report = root / "data/reports"
run = root / "runs/20261122_01"
action = os.environ["ACTION"]
resource.setrlimit(resource.RLIMIT_FSIZE, (6_150_000_000, 6_150_000_000))

def invoke(module, *args):
    sys.argv = ["job", *map(str, args)]
    import_module(module).main()

def usage():
    return int(subprocess.check_output(["du", "-s", "-B1", "."], cwd=root).split()[0])

if action == "prep":
    invoke("tools.prepare_real_learn2reg", "--staging-root", root/"data/staging",
           "--output-root", data, "--reports-dir", report, "--workers", 24, "--resume")
elif action == "check":
    plan = json.loads((data/".preprocessing_complete.json").read_text())
    assert plan["asset_count"] == 2877 and plan["status"] == "complete", plan
    invoke("tools.build_split_manifest", "--root", data, "--output", report/"splits.csv")
    invoke("tools.build_pair_manifest", "--root", data, "--output", report/"pairs.csv")
    with (report/"pairs.csv").open() as f:
        assert sum(1 for _ in csv.DictReader(f)) == 12678
    sys.argv = ["check","--device","cuda"]
    runpy.run_path(str(root/"code/support/check_geometry.py"),run_name="__main__")
elif action == "probe":
    from layout import probe
    records = probe(root,os.environ["PROBE_TASKS"].split(","))
    (admin/("timing"+os.environ["CUDA_VISIBLE_DEVICES"]+".json")).write_text(json.dumps(records))
elif action == "select":
    candidates = {"contiguous":{}, "channels_last_3d":{}}
    passed = True
    for gpu in os.environ["PROFILE_GPUS"].split(","):
        result = json.loads((admin/("timing"+gpu+".json")).read_text())
        for name in candidates:
            candidates[name].update(result[name])
        passed = passed and result["parity"]["passed"]
    layout = "contiguous"
    if passed and sum(candidates["channels_last_3d"].values()) < 0.90*sum(candidates["contiguous"].values()):
        layout = "channels_last_3d"
    timings=candidates[layout]
    assert set(timings)=={"oasis","ctct","nlst","mrct"}
    remaining=int((admin/"start_epoch").read_text())+86400-time.time()
    estimate=10000*sum(timings.values())*1.10+1200
    budget="full" if estimate < remaining else "quick"
    if budget=="quick" and 1000*sum(timings.values())*1.10+1200>=remaining:
        raise RuntimeError("neither historical budget fits")
    # Three earlier task checkpoints plus two live/during-replacement files.
    # Raw staging is disposable once the processed data pass all gates.
    before=usage()
    if before + 5*6_150_000_000+500_000_000 >= 50_000_000_000:
        raise RuntimeError("insufficient storage allowance for checkpoint retention")
    retained=usage()
    assert retained+5*6_150_000_000+500_000_000 < 50_000_000_000
    decision=dict(layout=layout,calibration=candidates,parity_passed=passed,timings=timings,full_estimate_s=estimate,remaining_s=remaining,budget=budget,
                  bytes_after_prep=before,retained_bytes=retained,raw_nlst_staged=(root/"data/staging/NLST2023").exists())
    (admin/"decision.json").write_text(json.dumps(decision,indent=2))
    print(decision,flush=True)
elif action == "train":
    from layout import use_layout
    use_layout(json.loads((admin/"decision.json").read_text())["layout"])
    import lib.source_runtime as rt
    original=rt._atomic_torch_save
    def guarded_save(payload,path):
        if usage()+6_150_000_000+250_000_000 >= 50_000_000_000:
            raise RuntimeError("checkpoint exceeds remaining storage budget")
        return original(payload,path)
    rt._atomic_torch_save=guarded_save
    budget=json.loads((admin/"decision.json").read_text())["budget"]
    invoke("scripts.train_fast","--method","samcl","--budget",budget,"--data-root",data,"--output-root",run.parent,
           "--run-dir",run,"--seed",42,"--physical-gpu",os.environ["CUDA_VISIBLE_DEVICES"])
elif action == "verify":
    from layout import use_layout
    use_layout(json.loads((admin/"decision.json").read_text())["layout"])
    chk=run/"checkpoints/after_mrct.pt"
    latest=run/"results/evaluation_latest.csv"
    invoke("scripts.evaluate_fast","--checkpoint",chk,"--data-root",data,"--output",latest)
    invoke("tools.verify_latest_csv","--checkpoint",chk,"--original",run/"results/evaluation.csv",
           "--latest",latest,"--output",run/"results/verification.json")
    import torch
    full = torch.load(chk,map_location="cpu",mmap=True,weights_only=False)
    export = {key:full[key] for key in ("model","resolved_config","global_step")}
    export["layout"] = json.loads((admin/"decision.json").read_text())["layout"]
    weights = run/"checkpoints/model_for_inference.pt"
    tmp = weights.with_suffix(".partial")
    torch.save(export,tmp)
    tmp.replace(weights)
    print("inference export", weights, weights.stat().st_size, flush=True)

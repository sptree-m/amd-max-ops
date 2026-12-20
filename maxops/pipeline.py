"""Sequential architecture design -> GPU train -> NPU compile/evaluate -> select."""
import argparse, json, os, subprocess, sys,time,math
from pathlib import Path
import numpy as np
from lab import dump
from .design import Design,merge_candidate,propose
from .queue import submit,wait
from .budget import estimate
from .train import files,check_splits

ROOT=Path(__file__).resolve().parents[1]

def summary(history,reference,drop,kind="npu"):
    def eligible(r):
        m=r.get(kind) or {}
        return (r.get("status")==("cpu_debug_ok" if kind=="cpu" else "ok")
                and (kind=="cpu" or m.get("eligible") is True)
                and reference is not None and math.isfinite(reference)
                and all(isinstance(m.get(k),(int,float)) and math.isfinite(m[k]) for k in ("score","p95_ms"))
                and m["score"]>=reference-drop and m["p95_ms"]>0)
    good=[r for r in history if eligible(r)]
    return min(good,key=lambda r:r[kind]["p95_ms"]) if good else None

def eval_model(model,folder,cfg,dataset,precision_opt=None,split="eval"):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    config=dict(cfg["npu"],model=str(Path(model).resolve()),eval_dir=str(dataset/split),calibration_dir=str(dataset/"calibration"),output=str(folder/"runs"),metric=None,evaluation=cfg["evaluation"])
    if precision_opt:
        precision,opt=precision_opt;config["precisions"]=[precision];config[precision+"_opts"]=[opt]
    dump(folder/"config.json",config)
    with open(folder/"npu.log","w") as f:
        subprocess.run([sys.executable,str(ROOT/"lab.py"),"run",str(folder/"config.json")]+(["--cpu-only"] if cfg.get("cpu_only") else []),stdout=f,stderr=subprocess.STDOUT,check=True)
    dirs=sorted((folder/"runs").iterdir())
    if len(dirs)!=1:raise ValueError("Unexpected run directory")
    run=dirs[0]
    best=json.loads((run/"best.json").read_text());base=json.loads((run/"baseline/result.json").read_text())
    return best,base,str(run)

def cli():
    p=argparse.ArgumentParser();p.add_argument("config");p.add_argument("--agent",action="store_true");p.add_argument("--holdout",action="store_true");p.add_argument("--cpu-only",action="store_true")
    a=p.parse_args();path=Path(a.config).resolve();cfg=json.loads(path.read_text());cfg["cpu_only"]=a.cpu_only
    if a.cpu_only and a.agent:raise ValueError("CPU-only mode uses configured grid")
    resolve=lambda p:(path.parent/p).resolve()
    dataset=resolve(cfg["dataset"]);queue=resolve(cfg["queue"])
    folds=["train","validation","calibration","eval"]+(["holdout"] if a.holdout else [])
    check_splits(*(files(dataset/s) for s in folds))
    base=Design.from_dict(json.loads(resolve(cfg["architecture"]).read_text()))
    lut=np.load(dataset/"lut.npy",allow_pickle=False,mmap_mode="r");views=lut.shape[0]
    run=resolve(cfg["output"])/(time.strftime("%Y%m%d-%H%M%S")+f"-{os.getpid()}")
    run.mkdir(parents=True);dump(run/"config.json",cfg)
    history=[];seen=set();reference=None;best=None
    for step in range(cfg["rounds"]+1):
        record={"trial":step,"status":"design"};folder=run/f"trial-{step:03}";folder.mkdir()
        try:
            if step==0:spec=base;reason="reference architecture"
            elif a.agent:
                # Do not pass paths, source files, datasets, raw errors, or private labels.
                brief=[{"design":r.get("design"),"status":r["status"],"budget":r.get("budget",{}).get("gops_per_frame"),"score":(r.get("npu") or {}).get("score"),"latency":(r.get("npu") or {}).get("p95_ms")} for r in history]
                parent=Design.from_dict(best["design"]) if best is not None else base
                spec,reason=propose(parent,brief,cfg.get("agent_timeout_sec",300))
            else:
                choices=cfg.get("grid",[])
                if step>len(choices):break
                spec=merge_candidate(base,choices[step-1]);reason="configured grid"
            record.update(design=spec.as_dict(),reason=reason)
            signature=json.dumps(spec.as_dict(),sort_keys=True)
            if signature in seen:raise ValueError("Duplicate architecture")
            seen.add(signature)
            b=estimate(spec,lut_views=views,**cfg["budget"]);record["budget"]=b
            if not b["pass"]:
                if step==0:raise RuntimeError("Reference exceeds budget; choose smaller reference")
                record["status"]="budget_rejected"
            else:
                job=submit(queue,spec);record.update(status="training",job=str(job))
                dump(folder/"state.json",record)
                model=wait(job,cfg["train_timeout_sec"])
                record.update(status="npu_evaluation",model=str(model));dump(folder/"state.json",record)
                npu,cpu,eval_run=eval_model(model,folder/"evaluation",cfg,dataset)
                record.update(status="cpu_debug_ok" if a.cpu_only else ("ok" if npu else "npu_no_eligible"),npu=npu,cpu=cpu,cpu_score=cpu.get("score"),quality_pass=(cpu if a.cpu_only else (npu or {})).get("evaluation",{}).get("pass"),eval_run=eval_run)
                if step==0:
                    reference=cpu.get("score")
                    if reference is None:raise RuntimeError("Reference task metric unavailable")
        except Exception as e:
            record.update(status="error",error=str(e))
        history.append(record);dump(folder/"state.json",record)
        best=summary(history,reference,cfg["cross_model_iou_drop"],"cpu" if a.cpu_only else "npu");dump(run/"history.json",history);dump(run/"best.json",None if a.cpu_only else best)
        if a.cpu_only:dump(run/"cpu_debug_best.json",best)
        print(json.dumps({"step":step,"status":record["status"],"best":best["trial"] if best else None}),flush=True)
        if step==0 and reference is None:raise RuntimeError("Reference failed. See trial-000/state.json")
    if a.holdout and best:
        npu,cpu,ev=eval_model(best["model"],run/"holdout",cfg,dataset,None if a.cpu_only else (best["npu"]["precision"],best["npu"]["opt"]),"holdout")
        dump(run/"holdout_result.json",{"fixed_trial":best["trial"],"measurement":npu,"cpu_debug":cpu if a.cpu_only else None,"cpu_score":cpu["score"],"eval_run":ev,"used_for_search":False})
    print(run)
if __name__=="__main__":cli()

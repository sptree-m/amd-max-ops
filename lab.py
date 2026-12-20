#!/usr/bin/env python3
"""Local BEV/NPU optimization controller. Run in AMD's Ryzen AI Python environment."""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EP = "VitisAIExecutionProvider"

def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def samples(folder, limit):
    paths = sorted(Path(folder).glob("*.npz"))[:limit]
    if not paths: raise ValueError(f"No NPZ samples in {folder}")
    return paths

def load_sample(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in data.files if not k.startswith("gt__")}

def input_digest(path):
    """Hash tensor content, not ZIP metadata or ground-truth labels."""
    h=hashlib.sha256()
    for name,value in sorted(load_sample(path).items()):
        x=np.ascontiguousarray(value)
        h.update(json.dumps([name,x.shape,x.dtype.str]).encode())
        h.update(x.tobytes())
    return h.digest()

def feeds(session, path):
    data = load_sample(path)
    names = {i.name for i in session.get_inputs()}
    if names != set(data): raise ValueError(f"Input names mismatch: expected {names}, got {set(data)}")
    return data

def compare(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite value or output shape mismatch")
    x = a.astype(np.float64).ravel(); y = b.astype(np.float64).ravel()
    if not x.size: raise ValueError("Empty output")
    den = np.linalg.norm(x)*np.linalg.norm(y)
    cos = float(np.dot(x,y)/den) if den else float(np.array_equal(x,y))
    rmse = float(np.sqrt(np.mean((x-y)**2))/max(np.sqrt(np.mean(x*x)),1e-8))
    return rmse, cos

def quantize(model, out, calibration):
    from onnxruntime.quantization.calibrate import CalibrationDataReader
    from quark.onnx import ModelQuantizer
    class Reader(CalibrationDataReader):
        def __init__(self): self.rewind()
        def get_next(self):
            p = next(self.iterator, None)
            return None if p is None else load_sample(p)
        def rewind(self): self.iterator = iter(calibration)
    try:
        from quark.onnx import QConfig
        config=QConfig.get_default_config("XINT8")
    except ImportError:
        from quark.onnx.quantization.config.config import Config, get_default_config
        config=Config(global_quant_config=get_default_config("XINT8"))
    ModelQuantizer(config).quantize_model(str(model),str(out),calibration_data_reader=Reader())

def make_session(model, trial, precision, opt, profile, analyze):
    import onnxruntime as ort
    so=ort.SessionOptions(); so.log_severity_level=1
    so.enable_profiling=profile
    if profile: so.profile_file_prefix=str(trial/"ort-profile")
    if precision=="cpu":
        return ort.InferenceSession(str(model),sess_options=so,providers=["CPUExecutionProvider"])
    if EP not in ort.get_available_providers():
        raise RuntimeError(f"{EP} unavailable; activate AMD SDK, do not pip replace ORT")
    opts={"cache_dir":str(trial/"cache"),"cache_key":"compiled","enable_cache_file_io_in_mem":"0"}
    if precision=="int8":
        opts.update(target="X2",opt_level=str(opt))
    else:
        conf={"passes":[{"name":"init","plugin":"vaip-pass_init"},{"name":"vaiml_partition","plugin":"vaip-pass_vaiml_partition","vaiml_config":{"optimize_level":opt,"preferred_data_storage":"auto"}}],"target":"VAIML","targets":[{"name":"VAIML","pass":["init","vaiml_partition"]}]}
        dump(trial/"bf16_config.json",conf)
        opts["config_file"]=str(trial/"bf16_config.json")
        if analyze:
            opts.update(ai_analyzer_visualization="1",ai_analyzer_profiling="1")
    s=ort.InferenceSession(str(model),sess_options=so,providers=[EP,"CPUExecutionProvider"],provider_options=[opts,{}])
    if EP not in s.get_providers(): raise RuntimeError("NPU provider fallback")
    return s

def score_fn(path):
    if not path: return None
    import importlib.util
    spec=importlib.util.spec_from_file_location("user_metric",path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module.score

def worker(job):
    t=Path(job["trial"]); model=Path(job["model"]); precision=job["precision"]
    paths=[Path(p) for p in job["eval"]]
    if precision=="int8":
        start=time.perf_counter()
        quantize(model,t/"quantized.onnx",[Path(p) for p in job["calibration"]])
        model=t/"quantized.onnx"; qsec=time.perf_counter()-start
    else: qsec=0
    start=time.perf_counter()
    s=make_session(model,t,precision,job["opt"],False,False)
    compile_sec=time.perf_counter()-start
    names=[o.name for o in s.get_outputs()]
    data=[feeds(s,p) for p in paths]
    for i in range(job["warmup"]): s.run(None,data[i%len(data)])
    timings=[]
    for i in range(job["runs"]):
        x=data[i%len(data)]
        start=time.perf_counter_ns(); s.run(None,x); timings.append((time.perf_counter_ns()-start)/1e6)
    # Measure accuracy separately, no profiling overhead or disk I/O in latency.
    normalized=[]; cos=[]; values=[]
    metric=score_fn(job.get("metric"))
    evaluator=None
    if job.get("evaluation") is not None:
        from maxops.evaluate import Evaluator
        evaluator=Evaluator(job["evaluation"])
    for idx,(p,x) in enumerate(zip(paths,data)):
        out=dict(zip(names,s.run(None,x)))
        if job["reference"]:
            np.savez_compressed(t/f"ref-{idx:05}.npz",**out)
        else:
            with np.load(Path(job["refdir"])/f"ref-{idx:05}.npz",allow_pickle=False) as base:
                if set(base.files)!=set(out): raise ValueError("Output names changed")
                for name in names:
                    r,c=compare(base[name],out[name]); normalized.append(r);cos.append(c)
        if metric or evaluator is not None:
            with np.load(p,allow_pickle=False) as z:
                labels={k[4:]:z[k] for k in z.files if k.startswith("gt__")}
            if evaluator is not None:evaluator.add(out,labels)
            if metric:
                v=float(metric(out,labels))
                if not np.isfinite(v): raise ValueError("Nonfinite metric")
                values.append(v)
    result={"precision":precision,"opt":job["opt"],"model":str(model),"source_model":job["model"],"compile_sec":compile_sec,"quantize_sec":qsec,
            "p50_ms":float(np.percentile(timings,50)),"p95_ms":float(np.percentile(timings,95)),
            "p99_ms":float(np.percentile(timings,99)),"mean_ms":float(np.mean(timings)),
            "max_nrmse":max(normalized,default=0.),"min_cos":min(cos,default=1.),
            "score":float(np.mean(values)) if values else None,"eval_samples":len(paths),"runs":len(timings)}
    if evaluator is not None:
        result["evaluation"]=evaluator.report()
        result["score"]=result["evaluation"]["overall"]["iou"]
    dump(t/"measurement.json",result)
    # Separate diagnostic session; its timings never enter the ranking.
    if precision!="cpu":
        print("MAXOPS_DIAGNOSTIC_SESSION_START",flush=True)
        try:
            d=make_session(model,t,precision,job["opt"],True,job.get("analyze",False) and precision=="bf16")
            d.run(None,data[0]); profile=d.end_profiling()
            result["profile"]=profile
        except Exception as e: result["profile_error"]=str(e)
    dump(t/"measurement.json",result)

def npu_evidence(log, profile=None):
    # AMD quicktest documents this execution statistic. Merely registering EP is insufficient.
    counts=re.findall(r"Actually running on NPU\s*[:=]?\s*(\d+)",log.split("MAXOPS_DIAGNOSTIC_SESSION_START",1)[0],re.I)
    if counts and max(map(int,counts))>0: return "confirmed_log"
    if profile and Path(profile).is_file():
        try:
            for e in json.loads(Path(profile).read_text()):
                if e.get("cat")=="Node" and e.get("args",{}).get("provider")==EP and e.get("dur",0)>0:
                    # An EP kernel event alone may hide internal CPU fallback.
                    return "ep_event_only"
        except Exception: pass
    return "unverified"

def admissible(r, base, cfg):
    if r.get("precision")=="cpu" or r.get("status")!="ok" or r.get("npu_evidence")!="confirmed_log": return False
    if r.get("evaluation",{}).get("pass") is False:return False
    if any(not isinstance(r.get(k),(int,float)) or not np.isfinite(r[k]) for k in ("max_nrmse","min_cos","p95_ms")):return False
    if r["p95_ms"]<=0:return False
    if r["max_nrmse"]>cfg["max_nrmse"] or r["min_cos"]<cfg["min_cos"]: return False
    if base["score"] is not None:
        if r["score"] is None or not np.isfinite(r["score"]) or not np.isfinite(base["score"]) or r["score"]<base["score"]-cfg["max_score_drop"]: return False
    return True

def run_cmd(cmd,cwd,log,timeout,env=None,stdin=None):
    with open(log,"w",encoding="utf-8") as f:
        p=subprocess.Popen(cmd,cwd=cwd,env=env,stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,text=True,start_new_session=True)
        try: p.communicate(stdin,timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal
            os.killpg(p.pid,signal.SIGKILL);p.wait();raise TimeoutError(f"Timeout: {cmd[0]}")
    if p.returncode: raise RuntimeError(f"Exit {p.returncode}; see {log}")

def launch(job, timeout):
    t=Path(job["trial"]);t.mkdir(parents=True,exist_ok=False); dump(t/"job.json",job)
    try:
        run_cmd([sys.executable,str(ROOT/"lab.py"),"_worker",str(t/"job.json")],t,t/"worker.log",timeout)
        r=json.loads((t/"measurement.json").read_text())
        r.update(status="ok",trial=t.name,npu_evidence="not_applicable" if job["precision"]=="cpu" else npu_evidence((t/"worker.log").read_text(errors="replace"),r.get("profile")))
    except Exception as e:
        r={"trial":t.name,"precision":job["precision"],"opt":job["opt"],"status":"error","reason":str(e)}
    dump(t/"result.json",r);return r

def publish(run, results, base, cfg):
    for r in results: r["eligible"]=admissible(r,base,cfg)
    good=sorted((r for r in results if r["eligible"]),key=lambda x:x["p95_ms"])
    dump(run/"results.json",results);dump(run/"best.json",good[0] if good else None)
    keys=["trial","precision","opt","status","eligible","npu_evidence","p50_ms","p95_ms","p99_ms","max_nrmse","min_cos","score","compile_sec","reason"]
    with open(run/"leaderboard.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");w.writeheader();w.writerows(good+[r for r in results if not r["eligible"]])

def graph_summary(model):
    import onnx
    from collections import Counter
    m=onnx.load(str(model),load_external_data=False)
    return {"ops":dict(Counter(n.op_type for n in m.graph.node)),"inputs":[x.name for x in m.graph.input],"outputs":[x.name for x in m.graph.output]}

def agent_propose(run, i, model, results, cfg):
    from agent import propose
    t=run/f"proposal-{i:03}";t.mkdir()
    return propose(t,graph_summary(model),results,cfg)

def main():
    p=argparse.ArgumentParser(); sp=p.add_subparsers(dest="action",required=True)
    a=sp.add_parser("run");a.add_argument("config");a.add_argument("--agent",action="store_true");a.add_argument("--execute-agent-code",action="store_true");a.add_argument("--cpu-only",action="store_true")
    a=sp.add_parser("_worker");a.add_argument("job")
    a=sp.add_parser("check")
    args=p.parse_args()
    if args.action=="_worker": worker(json.loads(Path(args.job).read_text()));return
    if args.action=="check":
        import onnxruntime as ort
        print(ort.__version__,ort.get_available_providers());print("NPU EP installed:",EP in ort.get_available_providers())
        if shutil.which("xrt-smi"): subprocess.run(["xrt-smi","examine"],check=False)
        return
    cfg=json.loads(Path(args.config).read_text())
    if args.cpu_only and args.agent:raise ValueError("CPU-only mode does not search NPU variants")
    if not cfg["precisions"] or not set(cfg["precisions"])<= {"bf16","int8"}: raise ValueError("Invalid precisions")
    for key in ("warmup","runs","eval_limit","calibration_limit","timeout_sec"):
        if type(cfg[key]) is not int or cfg[key]<=0: raise ValueError(f"Invalid {key}")
    cwd=Path(args.config).resolve().parent
    resolve=lambda p: str((cwd/p).resolve())
    model=Path(resolve(cfg["model"])); run=Path(resolve(cfg["output"]))/(time.strftime("%Y%m%d-%H%M%S")+f"-{os.getpid()}");run.mkdir(parents=True)
    ev=samples(resolve(cfg["eval_dir"]),cfg["eval_limit"])
    ca=samples(resolve(cfg["calibration_dir"]),cfg["calibration_limit"]) if "int8" in cfg["precisions"] and not args.cpu_only else []
    if set(ev)&set(ca) or {input_digest(x) for x in ev}&{input_digest(x) for x in ca}: raise ValueError("Calibration/evaluation overlap")
    dump(run/"config_snapshot.json",cfg)
    dump(run/"manifest.json",{"model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
         "python":sys.version,"eval_files":list(map(str,ev)),"calibration_files":list(map(str,ca))})
    job=dict(model=str(model),eval=list(map(str,ev)),calibration=list(map(str,ca)),warmup=cfg["warmup"],runs=cfg["runs"],metric=resolve(cfg["metric"]) if cfg.get("metric") else None,analyze=cfg.get("analyze",False),evaluation=cfg.get("evaluation"))
    base=launch(dict(job,trial=str(run/"baseline"),precision="cpu",opt=0,reference=True),cfg["timeout_sec"])
    if base["status"]!="ok": raise RuntimeError(f"Baseline failed: {base}")
    job.update(reference=False,refdir=str(run/"baseline"));results=[]
    if args.cpu_only:
        r=launch(dict(job,trial=str(run/"cpu-repeat"),precision="cpu",opt=0),cfg["timeout_sec"])
        dump(run/"cpu_repeat.json",r);publish(run,[],base,cfg)
        if r["status"]!="ok" or r["max_nrmse"]>1e-6 or r["min_cos"]<.999999:raise RuntimeError("CPU repeat failed")
        print("CPU-only results:",run);return
    for precision in cfg["precisions"]:
        for opt in cfg[f"{precision}_opts"]:
            r=launch(dict(job,trial=str(run/f"{len(results):03}-{precision}-{opt}"),precision=precision,opt=opt),cfg["timeout_sec"])
            results.append(r);publish(run,results,base,cfg);print(r,flush=True)
    if args.agent:
        if not os.environ.get("ANTHROPIC_BASE_URL") or not os.environ.get("ANTHROPIC_MODEL"): raise RuntimeError("Configure Qwen endpoint before agent use")
        from agent import build_variant
        for i in range(cfg.get("agent_rounds",3)):
            try:
                best=json.loads((run/"best.json").read_text())
                parent=Path(best["source_model"]) if best else model
                proposal,t=agent_propose(run,i,parent,results,cfg)
                if not args.execute_agent_code: print(f"Review proposed rewrite: {t}");continue
                variant=build_variant(t,parent,cfg["timeout_sec"])
                precision=proposal["precision"];opt=proposal["opt"]
                if precision not in cfg["precisions"] or opt not in cfg[f"{precision}_opts"]: raise ValueError("Disallowed trial parameters")
                r=launch(dict(job,model=str(variant),trial=str(run/f"agent-{i:03}-{precision}"),precision=precision,opt=opt),cfg["timeout_sec"])
                results.append(r);publish(run,results,base,cfg);print(r,flush=True)
            except Exception as e:
                dump(run/f"agent-error-{i:03}.json",{"error":str(e)});print(e,file=sys.stderr,flush=True)
    print("Results:",run)
if __name__=="__main__":main()

"""Claude Code via an existing Anthropic-compatible Qwen endpoint."""
import json, os, shutil, sys, subprocess
from pathlib import Path
from lab import dump, run_cmd

def parse_reply(raw):
    wrapper=json.loads(raw)
    if wrapper.get("is_error"): raise RuntimeError("Claude Code request failed")
    obj=wrapper.get("structured_output") or wrapper.get("result")
    if isinstance(obj,str):
        obj=obj.strip()
        if obj.startswith("```"): obj="\n".join(obj.splitlines()[1:-1])
        obj=json.loads(obj)
    if not isinstance(obj,dict) or set(obj)!={"reason","precision","opt","source"}: raise ValueError("Invalid proposal schema")
    if obj["precision"] not in {"bf16","int8"} or type(obj["opt"]) is not int: raise ValueError("Invalid options")
    if not isinstance(obj["reason"],str) or not isinstance(obj["source"],str) or len(obj["source"])>24000: raise ValueError("Invalid source")
    compile(obj["source"],"rewrite.py","exec")
    return obj

def propose(t, graph, results, cfg):
    endpoint=os.environ.get("ANTHROPIC_BASE_URL")
    model=os.environ.get("ANTHROPIC_MODEL")
    if not endpoint or not model: raise RuntimeError("Set ANTHROPIC_BASE_URL and ANTHROPIC_MODEL for Qwen")
    if not shutil.which("claude"): raise RuntimeError("Claude Code CLI not installed")
    # Only graph structure and scalar aggregate experiment results are sent.
    keys=("trial","precision","opt","status","eligible","npu_evidence","p95_ms","max_nrmse","min_cos","score")
    history=[{k:r[k] for k in keys if k in r} for r in results[-20:]]
    payload={"graph":graph,"history":history,"allowed_precision":cfg["precisions"],"allowed_opts":{p:cfg[p+"_opts"] for p in cfg["precisions"]},"max_nrmse":cfg["max_nrmse"],"min_cos":cfg["min_cos"]}
    prompt="""You optimize camera BEV ONNX graphs for AMD XDNA2 NPU. Output only one JSON object with keys reason, precision, opt, source. source is Python code defining rewrite(model) returning an onnx.ModelProto. Use onnx/numpy, preserve external input/output names, shapes, dtype, semantics and pretrained weights; do not alter reference/evaluation, fabricate results, train, download, access filesystem or network. Optimize graph operators such as constant-folding or layout conversions, avoid unsupported dynamic operations, preserve predictions. A no-op is valid if uncertain. Choose one novel candidate based on measured history; never claim unmeasured performance. Data follows:\n"""+json.dumps(payload,ensure_ascii=False)
    # No tools, MCP, hooks, local repository discovery. No private images, weights or raw logs in prompts.
    env=os.environ.copy();env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",DISABLE_TELEMETRY="1")
    proc=subprocess.run(["claude","--bare","-p","--tools","","--disallowedTools","mcp__*","--output-format","json","--model",model],input=prompt,cwd=t,env=env,text=True,capture_output=True,timeout=cfg.get("agent_timeout_sec",300))
    if proc.returncode: raise RuntimeError(f"Claude Code failed ({proc.returncode}); check API protocol/model/context and credentials")
    obj=parse_reply(proc.stdout)
    dump(t/"proposal.json",obj);(t/"rewrite.py").write_text(obj["source"],encoding="utf-8")
    return obj,t

def build_variant(t, model, timeout):
    bwrap=shutil.which("bwrap")
    if not bwrap: raise RuntimeError("bubblewrap required; no unsandboxed execution fallback")
    if os.geteuid()==0: raise RuntimeError("Run the lab as a non-root dedicated user")
    out=t/"build";out.mkdir()
    # Stage only a self-contained base model and generated script, not any datasets, secrets or repo.
    import onnx
    m=onnx.load(str(model),load_external_data=False)
    from onnx.external_data_helper import _get_all_tensors
    if any(x.data_location==onnx.TensorProto.EXTERNAL or x.external_data for x in _get_all_tensors(m)): raise ValueError("Agent path requires self-contained ONNX")
    py=Path(sys.executable).absolute()
    cmd=[bwrap,"--unshare-all","--die-with-parent","--new-session","--clearenv","--setenv","PATH","/usr/bin:/bin","--setenv","HOME","/tmp","--setenv","PYTHONDONTWRITEBYTECODE","1","--setenv","OPENBLAS_NUM_THREADS","1","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    for d in ("/usr","/bin","/lib","/lib64"):
        if Path(d).exists(): cmd+=["--ro-bind",d,d]
    if not str(py).startswith("/usr/"):
        cmd+=["--ro-bind",sys.prefix,sys.prefix]
    cmd+=["--ro-bind",str(Path(model).resolve()),"/input.onnx","--ro-bind",str(t/"rewrite.py"),"/rewrite.py","--ro-bind",str(Path(__file__).with_name("rewrite_worker.py")),"/worker.py","--bind",str(out),"/output","--chdir","/tmp",str(py),"/worker.py"]
    run_cmd(cmd,t,t/"build.log",timeout)
    variant=out/"candidate.onnx"
    if not variant.is_file() or variant.is_symlink() or variant.stat().st_size>2*1024**3: raise RuntimeError("Missing or unsafe candidate")
    # Re-check output before loading into the hardware runtime.
    candidate=onnx.load(str(variant),load_external_data=False)
    if any(x.data_location==onnx.TensorProto.EXTERNAL or x.external_data for x in _get_all_tensors(candidate)):
        raise ValueError("Agent output has external data")
    onnx.checker.check_model(candidate)
    return variant

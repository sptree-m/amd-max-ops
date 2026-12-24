"""Shared POSIX filesystem queue: GPU worker pulls jobs, NPU host never needs SSH credentials."""
import argparse,json,os,time,uuid
from pathlib import Path
from .design import Design
from lab import dump

def submit(root,spec):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    job=root/uuid.uuid4().hex;job.mkdir()
    dump(job/"design.json",spec.as_dict())
    dump(job/"state.json",{"state":"pending","created":time.time()})
    (job/"pending").touch()
    return job

def claim(root):
    for job in sorted(Path(root).glob("*")):
        if not job.is_dir() or job.is_symlink() or len(job.name)!=32 or any(c not in "0123456789abcdef" for c in job.name):continue
        try:(job/"pending").rename(job/"claimed")
        except FileNotFoundError:continue
        dump(job/"state.json",{"state":"running","started":time.time(),"pid":os.getpid()})
        return job
    return None

def process(job,dataset,epochs,batch,device,seed,bev_bn=False):
    from .train import train_export
    try:
        spec=Design.from_dict(json.loads((job/"design.json").read_text()))
        train_export(spec,dataset,job/"artifacts",epochs,batch,device,seed,bev_bn=bev_bn)
        dump(job/"state.json",{"state":"done","finished":time.time()})
    except Exception as exc:
        dump(job/"state.json",{"state":"failed","error":str(exc),"finished":time.time()})

def wait(job,timeout,poll=2):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        s=json.loads((job/"state.json").read_text())
        if s["state"]=="done":
            model=job/"artifacts/model.onnx"
            if not model.is_file():raise RuntimeError("Missing trained model")
            return model
        if s["state"]=="failed":raise RuntimeError(s["error"])
        time.sleep(poll)
    raise TimeoutError(f"GPU job still not complete: {job}; inspect queue; no automatic duplicate retry")

def cli():
    p=argparse.ArgumentParser();p.add_argument("--queue",required=True);p.add_argument("--dataset",required=True)
    p.add_argument("--epochs",type=int,default=3);p.add_argument("--batch",type=int,default=4)
    p.add_argument("--device",default="cuda");p.add_argument("--seed",type=int,default=42);p.add_argument("--once",action="store_true")
    p.add_argument("--bev-bn", action="store_true",
                   help="Train with BEV batch normalization and a zero-initialized range kernel, fold for deployment")
    a=p.parse_args()
    if min(a.epochs,a.batch)<1:raise ValueError("Training bounds")
    while True:
        job=claim(a.queue)
        if job:process(job,a.dataset,a.epochs,a.batch,a.device,a.seed,a.bev_bn)
        if a.once:return
        if not job:time.sleep(2)
if __name__=="__main__":cli()

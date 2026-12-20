"""Download just the validation sample from a public PandaSet ZIP mirror.
Dataset CC BY 4.0; retain attribution. Does not execute files from the archive.
"""
import argparse,hashlib,json
from pathlib import Path
URL="https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"

def cli():
    from remotezip import RemoteZip
    p=argparse.ArgumentParser();p.add_argument("output");p.add_argument("--manifest",default="docs/pandaset_sample.json");a=p.parse_args()
    root=Path(a.output);manifest=json.loads(Path(a.manifest).read_text())
    with RemoteZip(URL,timeout=60) as z:
        for name,expected in manifest["sha256"].items():
            dest=root/name
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==expected:continue
            info=z.getinfo("pandaset/"+name)
            if info.file_size>16_000_000 or info.compress_size>16_000_000:raise ValueError("Sample entry too large")
            data=z.read(info)
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError(f"Hash mismatch: {name}")
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data);print(name,flush=True)
if __name__=="__main__":cli()

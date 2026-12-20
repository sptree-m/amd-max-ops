"""Decode the legacy PandaSet numeric LiDAR pickle layout without executing pickle.
Unsupported layouts deliberately fail; use trusted official devkit conversion instead.
"""
import argparse,gzip,pickletools
from pathlib import Path
import numpy as np

def decode(path):
    with gzip.open(path,"rb") as f:
        data=f.read(32_000_001)
    if len(data)>32_000_000:raise ValueError("Point file too large")
    ops=list(pickletools.genops(data))
    strings=[v for o,v,_ in ops if o.name=="BINUNICODE"]
    if not all(s in strings for s in ("_data","x","y","z","i","t","d","f8","i8","<")):raise ValueError("Unsupported column layout")
    idx=strings.index("x")
    if strings[idx:idx+6]!=["x","y","z","i","t","d"]:raise ValueError("Unexpected column order")
    blobs=[v for o,v,_ in ops if o.name=="BINBYTES"]
    if len(blobs)!=2 or not len(blobs[1]) or len(blobs[1])%8 or len(blobs[0])!=5*len(blobs[1]):raise ValueError("Unsupported numeric blocks")
    n=len(blobs[1])//8
    # Expected C-contiguous (5,N) float64 and (1,N) sensor ID blocks.
    for blob,rows in zip(blobs,(5,1)):
        i=next(i for i,(o,v,p) in enumerate(ops) if o.name=="BINBYTES" and v is blob)
        before=ops[max(0,i-35):i]
        if not any(before[j][1:2]==(rows,) and before[j+1][1:2]==(n,) and before[j+2][0].name=="TUPLE2" for j in range(len(before)-2)):raise ValueError("Unexpected block shape")
    points=np.frombuffer(blobs[0],dtype="<f8").reshape(5,n)[:3].T.copy()
    if not np.isfinite(points).all():raise ValueError("Nonfinite coordinates")
    return points

def cli():
    p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args()
    for f in sorted(Path(a.root).glob("*/lidar/*.pkl.gz")):
        p=f.with_suffix("").with_suffix(".npy");np.save(p,decode(f));print(p)
if __name__=="__main__":cli()

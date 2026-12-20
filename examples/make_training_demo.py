"""Synthetic learnable camera->BEV labels; no real vehicle or Euro NCAP data."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]/"data/scene_dataset";root.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(4);h,w=64,96;bh,bw=32,32
yy,xx=np.meshgrid(np.arange(bh)*2,np.arange(bw)*3,indexing="ij")
lut=np.stack([np.zeros_like(yy),yy,xx],axis=-1)[None].astype(np.int64);np.save(root/"lut.npy",lut)
for split,count in (("train",48),("validation",16),("calibration",16),("eval",16),("holdout",16)):
    p=root/split;p.mkdir(exist_ok=True)
    for i in range(count):
        im=rng.random((1,1,3,h,w),dtype=np.float32)
        signal=im[0,0,0,yy,xx];mask=(signal>.5).astype(np.uint8)
        distance=np.where(mask,5+10*signal,np.nan).astype(np.float32)
        np.savez_compressed(p/f"{i:04}.npz",image=im,gt__mask=mask,gt__distance=distance,gt__scenario=np.array(["synthetic"]))
print(root)

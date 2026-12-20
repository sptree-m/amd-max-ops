"""Validated architecture search space; Qwen never executes arbitrary training code."""
import argparse, dataclasses, json, os, subprocess
from pathlib import Path

@dataclasses.dataclass(frozen=True)
class Design:
    cameras:int=1
    image_h:int=64
    image_w:int=96
    bev_h:int=32
    bev_w:int=32
    classes:int=2
    width:int=16
    encoder_blocks:int=2
    bev_blocks:int=2
    stride:int=2
    kernel:int=3
    activation:str="relu"

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d,dict) or set(d)-{f.name for f in dataclasses.fields(cls)}:
            raise ValueError("Unexpected architecture fields")
        x=cls(**d)
        for f in dataclasses.fields(cls):
            if f.name!="activation" and type(getattr(x,f.name)) is not int: raise ValueError(f.name)
        if not 1<=x.cameras<=8 or not 8<=x.image_h<=2048 or not 8<=x.image_w<=4096: raise ValueError("Input geometry")
        if not 2<=x.bev_h<=512 or not 2<=x.bev_w<=512 or not 2<=x.classes<=64: raise ValueError("BEV geometry")
        if x.width not in (8,16,24,32,48,64,96,128) or x.encoder_blocks not in range(1,7) or x.bev_blocks not in range(1,7): raise ValueError("Search bounds")
        if x.stride not in (1,2,4) or x.kernel not in (1,3,5) or x.activation not in ("relu","relu6"): raise ValueError("Unsupported operation")
        return x

    def as_dict(self):return dataclasses.asdict(self)

VARIABLES=("width","encoder_blocks","bev_blocks","stride","kernel","activation")

def merge_candidate(base, changes):
    if not isinstance(changes,dict) or not changes or set(changes)-set(VARIABLES): raise ValueError("Only search fields may change")
    return Design.from_dict(base.as_dict()|changes)

def propose(base, history, timeout=300):
    url=os.environ.get("ANTHROPIC_BASE_URL");model=os.environ.get("ANTHROPIC_MODEL")
    if not url or not model:raise ValueError("Configure existing Anthropic-compatible Qwen endpoint")
    # Only aggregate metrics and model geometry, never raw input, weights or credentials.
    prompt=("Design a fast camera BEV architecture for AMD XDNA2 NPU. Return only JSON with keys changes, reason. "
            "Keep input/output geometry fixed. Change only values from search space. Consider latency, accuracy, GOP and failures; never invent results. "
            +json.dumps({"base":base.as_dict(),"search":{"width":[8,16,24,32,48,64,96,128],"encoder_blocks":[1,2,3,4,5,6],"bev_blocks":[1,2,3,4,5,6],"stride":[1,2,4],"kernel":[1,3,5],"activation":["relu","relu6"]},"history":history[-20:]}))
    env=os.environ.copy()
    env.update(CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",DISABLE_TELEMETRY="1")
    r=subprocess.run(["claude","--bare","-p","--tools","","--disallowedTools","mcp__*","--output-format","json","--model",model],input=prompt,text=True,capture_output=True,timeout=timeout,env=env)
    if r.returncode:raise RuntimeError(f"Claude Code exit={r.returncode}")
    envelope=json.loads(r.stdout)
    if envelope.get("is_error"):raise RuntimeError("Qwen response error")
    ans=envelope.get("structured_output") or envelope.get("result")
    if isinstance(ans,str):
        ans=ans.strip()
        if ans.startswith("```"):ans="\n".join(ans.splitlines()[1:-1])
        ans=json.loads(ans)
    if not isinstance(ans,dict) or set(ans)!={"changes","reason"} or not isinstance(ans["reason"],str):raise ValueError("Bad Qwen design response")
    return merge_candidate(base,ans["changes"]),ans["reason"][:1000]

def build_model(spec, lut):
    """lut[K, Hbev, Wbev, 3] integer camera,y,x at input resolution, camera=-1 invalid."""
    import numpy as np
    import torch
    from torch import nn
    lut=np.asarray(lut)
    if lut.ndim!=4 or lut.shape[1:]!=(spec.bev_h,spec.bev_w,3) or not np.issubdtype(lut.dtype,np.integer) or not 1<=len(lut)<=8:
        raise ValueError("Invalid LUT")
    cam,y,x=np.moveaxis(lut,-1,0)
    valid=cam>=0
    if np.any(cam<-1) or np.any(valid&((cam>=spec.cameras)|(y<0)|(y>=spec.image_h)|(x<0)|(x>=spec.image_w))):raise ValueError("LUT out of range")
    fh=(spec.image_h+spec.stride-1)//spec.stride;fw=(spec.image_w+spec.stride-1)//spec.stride
    idx=np.where(valid,cam*fh*fw+(y//spec.stride)*fw+x//spec.stride,0).astype(np.int64)
    weights=(valid.astype(np.float32)/np.maximum(valid.sum(axis=0,keepdims=True),1)).astype(np.float32)
    def stack(cin,blocks,stride):
        layers=[]
        for i in range(blocks):
            layers.extend([nn.Conv2d(cin if i==0 else spec.width,spec.width,spec.kernel,stride if i==0 else 1,padding=spec.kernel//2),
                           nn.ReLU() if spec.activation=="relu" else nn.ReLU6()])
        return nn.Sequential(*layers)
    class BEV(nn.Module):
        def __init__(self):
            super().__init__()
            self.image_encoder=stack(3,spec.encoder_blocks,spec.stride)
            self.bev_encoder=stack(spec.width,spec.bev_blocks,1)
            self.cls=nn.Conv2d(spec.width,spec.classes,1)
            self.distance=nn.Sequential(nn.Conv2d(spec.width,1,1),nn.ReLU())
            # Predict a normalized range, then convert to metres. Positive initial bias
            # avoids an initially dead ReLU distance head.
            nn.init.constant_(self.distance[0].bias,0.5)
            self.register_buffer("indices",torch.from_numpy(idx.reshape(-1)))
            self.register_buffer("weights",torch.from_numpy(weights.reshape(1,1,*weights.shape)))
        def forward(self,image):
            b=image.shape[0]
            f=self.image_encoder(image.reshape(-1,3,spec.image_h,spec.image_w))
            f=f.reshape(b,spec.cameras,spec.width,fh,fw).permute(0,2,1,3,4).reshape(b,spec.width,-1)
            p=torch.index_select(f,2,self.indices).reshape(b,spec.width,len(lut),spec.bev_h,spec.bev_w)
            p=(p*self.weights).sum(dim=2)
            z=self.bev_encoder(p)
            return self.cls(z),self.distance(z)*30.0
    return BEV()

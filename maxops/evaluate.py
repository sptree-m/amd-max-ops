"""Perception-only scenario evaluation — never returns official Euro NCAP points."""
import math
from collections import defaultdict
import numpy as np

class Stats:
    def __init__(self):
        self.frames=0;self.tp=0;self.fp=0;self.fn=0;self.known=0
        self.dist=defaultdict(lambda:[0,0.,0.])
    def add(self, pred, gt, distance, target):
        self.frames+=1
        valid=gt!=255;pos=(gt>0)&valid;det=(pred>0)&valid
        self.known+=int(valid.sum());self.tp+=int((pos&det).sum());self.fp+=int((~pos&det).sum());self.fn+=int((pos&~det).sum())
        ok=pos&np.isfinite(target)&(target>=0)
        if not np.isfinite(distance[ok]).all():raise ValueError("Invalid predicted distance")
        for label,sel in (("all",ok),("0-30m",ok&(target<30)),("30-60m",ok&(target>=30)&(target<60)),("60m+",ok&(target>=60))):
            e=(distance[sel]-target[sel]).astype(np.float64)
            s=self.dist[label];s[0]+=e.size;s[1]+=float(np.abs(e).sum());s[2]+=float((e*e).sum())
    def report(self):
        div=lambda a,b:a/b if b else None
        return {"frames":self.frames,"known_cells":self.known,"positive_cells":self.tp+self.fn,
                "iou":div(self.tp,self.tp+self.fp+self.fn),"recall":div(self.tp,self.tp+self.fn),
                "precision":div(self.tp,self.tp+self.fp),
                "distance":{k:{"count":v[0],"mae_m":div(v[1],v[0]),"rmse_m":math.sqrt(v[2]/v[0]) if v[0] else None} for k,v in self.dist.items()}}

class Evaluator:
    def __init__(self, cfg):
        self.cfg=cfg;self.all=Stats();self.groups=defaultdict(Stats)
    def add(self, outputs, labels):
        logits=np.asarray(outputs["logits"]);distance=np.asarray(outputs["distance"])
        if logits.ndim!=4 or logits.shape[0]!=1 or logits.shape[1]<2 or not np.isfinite(logits).all():raise ValueError("Expected finite logits [1,C,H,W]")
        pred=logits.argmax(axis=1)[0];gt=np.asarray(labels["mask"])
        target=np.asarray(labels["distance"])
        if gt.shape==(1,*pred.shape):gt=gt[0]
        if target.shape==(1,*pred.shape):target=target[0]
        if distance.shape!=(1,1,*pred.shape) or gt.shape!=pred.shape or target.shape!=pred.shape:raise ValueError("Evaluation shape mismatch")
        if not np.issubdtype(gt.dtype,np.integer) or np.any((gt!=255)&((gt<0)|(gt>=logits.shape[1]))):raise ValueError("Invalid occupancy labels")
        args=(pred,gt,distance[0,0],target)
        self.all.add(*args)
        tags=np.asarray(labels.get("scenario",[])).reshape(-1)
        if tags.size and tags.dtype.kind not in ("U","S"):raise ValueError("Scenario tags must be strings")
        for tag in sorted(set(map(str,tags))):
            if not tag or tag=="overall" or len(tag)>128:raise ValueError("Invalid scenario tag")
            self.groups[tag].add(*args)
    def report(self):
        overall=self.all.report();groups={k:v.report() for k,v in self.groups.items()};fail=[]
        scopes={"overall":overall,**groups}
        for name,rule in self.cfg.get("requirements",{}).items():
            v=scopes.get(name)
            if v is None:fail.append(f"{name}: missing");continue
            for key,minimum in (("frames","min_frames"),("iou","min_iou"),("recall","min_recall"),("precision","min_precision")):
                if minimum in rule and (v[key] is None or v[key]<rule[minimum]):fail.append(f"{name}: {key}")
            for band,limits in rule.get("distance",{}).items():
                d=v["distance"].get(band,{})
                if d.get("count",0)<limits.get("min_count",1):fail.append(f"{name}: {band} too few distance cells")
                for m,field in (("max_mae_m","mae_m"),("max_rmse_m","rmse_m")):
                    if m in limits and (d.get(field) is None or d[field]>limits[m]):fail.append(f"{name}: {band} {field}")
        if overall["iou"] is None:fail.append("overall: no positive union")
        if not overall["positive_cells"]:fail.append("overall: no positive ground truth")
        elif overall["recall"]==0:fail.append("overall: no true positive detections")
        return {"overall":overall,"scenarios":groups,"pass":not fail,"failures":fail,"metric_kind":"occupancy_cell_perception_not_ncap_score"}

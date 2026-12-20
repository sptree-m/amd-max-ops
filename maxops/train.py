"""Trusted generic BEV trainer; runs on GPU host, exports static ONNX."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np
from .design import Design, build_model

def files(folder):
    result=sorted(Path(folder).glob("*.npz"))
    if not result:raise ValueError(f"No samples: {folder}")
    return result

def check_splits(*groups):
    seen=set()
    for group in groups:
        # Detect identical *inputs*, even if labels/metadata were reserialized.
        hashes=set()
        for p in group:
            with np.load(p,allow_pickle=False) as z:
                image=np.asarray(z["image"],dtype=np.float32)
                if image.ndim==5 and image.shape[0]==1:image=image[0]
                image=np.ascontiguousarray(image)
                hashes.add(hashlib.sha256(str((image.shape,image.dtype)).encode()+image.tobytes()).digest())
        if seen&hashes:raise ValueError("Cross-split identical image")
        seen.update(hashes)

def train_export(spec, dataset, output, epochs=3, batch=4, device="cuda", seed=42):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    if type(epochs) is not int or type(batch) is not int or min(epochs,batch)<1:raise ValueError("Training bounds")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    dataset=Path(dataset)
    train,valid=files(dataset/"train"),files(dataset/"validation")
    check_splits(train,valid)
    lut=np.load(dataset/"lut.npy",allow_pickle=False)
    if device.startswith("cuda") and not torch.cuda.is_available():raise RuntimeError("GPU unavailable; CPU training requires explicit --device cpu")
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    class DS(Dataset):
        def __init__(self,items):self.items=items
        def __len__(self):return len(self.items)
        def __getitem__(self,i):
            with np.load(self.items[i],allow_pickle=False) as z:
                x=np.asarray(z["image"],dtype=np.float32); y=np.asarray(z["gt__mask"],dtype=np.int64);d=np.asarray(z["gt__distance"],dtype=np.float32)
            if x.shape==(1,spec.cameras,3,spec.image_h,spec.image_w):x=x[0]
            if y.shape==(1,spec.bev_h,spec.bev_w):y=y[0]
            if d.shape==(1,spec.bev_h,spec.bev_w):d=d[0]
            if x.shape!=(spec.cameras,3,spec.image_h,spec.image_w) or y.shape!=(spec.bev_h,spec.bev_w) or d.shape!=y.shape:raise ValueError("Sample shape")
            if not np.isfinite(x).all() or np.any((y!=255)&((y<0)|(y>=spec.classes))):raise ValueError("Invalid labels/input")
            return torch.from_numpy(x),torch.from_numpy(y),torch.from_numpy(d)
    # Training-only class frequencies; avoid letting sparse occupancy collapse
    # into an all-background model. Square-root weighting limits extremes.
    counts=np.zeros(spec.classes,dtype=np.int64)
    for item in train:
        with np.load(item,allow_pickle=False) as z:
            mask=z["gt__mask"]
            for c in range(spec.classes):counts[c]+=np.count_nonzero(mask==c)
    if not counts.sum():raise ValueError("No known training labels")
    weights=np.sqrt(max(counts.max(),1)/np.maximum(counts,1)).clip(1,10)
    class_weights=torch.tensor(weights,dtype=torch.float32,device=device)
    model=build_model(spec,lut).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    def epoch(items,training):
        model.train(training);total=0.;count=0
        with torch.set_grad_enabled(training):
            for x,y,d in DataLoader(DS(items),batch_size=batch,shuffle=training):
                x,y,d=x.to(device),y.to(device),d.to(device)
                cls,p=model(x);p=p[:,0]
                valid_y=y!=255
                valid_d=torch.isfinite(d)&(d>=0)&valid_y&(y>0)
                if not valid_y.any():continue
                loss=F.cross_entropy(cls,y,ignore_index=255,weight=class_weights)
                # Foreground overlap term aligns training with the occupancy IoU
                # gate, while excluding unknown cells. CE still supervises classes.
                foreground=valid_y&(y>0)
                if foreground.any():
                    prob=1-cls.softmax(dim=1)[:,0]
                    p_fg=prob[valid_y];t_fg=foreground[valid_y].to(p_fg.dtype)
                    dice=(2*(p_fg*t_fg).sum()+1)/(p_fg.sum()+t_fg.sum()+1)
                    loss+=0.5*(1-dice)
                if valid_d.any():loss+=F.smooth_l1_loss(p[valid_d]/30.,d[valid_d]/30.)
                if training:
                    optimizer.zero_grad();loss.backward();optimizer.step()
                total+=loss.item()*len(x);count+=len(x)
        if not count or not np.isfinite(total):raise ValueError("Invalid epoch")
        return total/count
    best=float("inf");history=[]
    for e in range(epochs):
        tr=epoch(train,True);va=epoch(valid,False)
        history.append({"epoch":e+1,"train_loss":tr,"validation_loss":va})
        if va<best:
            best=va;torch.save(model.state_dict(),output/"weights.pt")
    model.load_state_dict(torch.load(output/"weights.pt",map_location=device,weights_only=True))
    model.eval()
    dummy=torch.zeros(1,spec.cameras,3,spec.image_h,spec.image_w,device=device)
    torch.onnx.export(model,dummy,str(output/"model.onnx"),input_names=["image"],output_names=["logits","distance"],opset_version=17,dynamo=False)
    (output/"training.json").write_text(json.dumps({"history":history,"design":spec.as_dict(),"device":device,"seed":seed,"class_counts":counts.tolist(),"class_weights":weights.tolist(),"distance_scale_m":30.0},indent=2))
    return output/"model.onnx"

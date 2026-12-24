"""Trusted generic BEV trainer; runs on GPU host, exports static ONNX."""
import hashlib, json, random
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

def loss_terms(logits, distance, y, d, class_weights):
    """Return additive terms. Callers skip fully unlabelled batches."""
    import torch
    import torch.nn.functional as F
    valid = y != 255
    if not valid.any():
        raise ValueError("No known labels")
    fg = valid & (y > 0)
    ce = F.cross_entropy(logits, y, ignore_index=255, weight=class_weights)
    dice = ce.new_zeros(())
    if fg.any():
        prob = (1 - logits.softmax(dim=1)[:, 0])[valid]
        target = fg[valid].to(prob.dtype)
        dice = 0.5 * (1 - (2 * (prob * target).sum() + 1) /
                      (prob.sum() + target.sum() + 1))
    measured = fg & torch.isfinite(d) & (d >= 0)
    regression = ce.new_zeros(())
    if measured.any():
        regression = F.smooth_l1_loss(distance[:, 0][measured] / 30., d[measured] / 30.)
    return {"ce": ce, "half_dice_loss": dice, "range_loss": regression}


def training_model(spec, lut, bev_bn=False):
    """Optional tiny-sample recipe. No changes to the deployment design."""
    import torch.nn as nn
    model = build_model(spec, lut)
    if bev_bn:
        layers = []
        for layer in model.bev_encoder:
            layers.append(layer)
            if isinstance(layer, nn.Conv2d):
                layers.append(nn.BatchNorm2d(layer.out_channels, momentum=0.3))
        model.bev_encoder = nn.Sequential(*layers)
        # Keep the initial 15 m bias. Random normalized activations can push
        # the range head into its inactive ReLU region on small batches.
        nn.init.zeros_(model.distance[0].weight)
    return model


def fold_bev_bn(model):
    """Fold running statistics in eval mode and restore original state keys."""
    import torch.nn as nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval
    if model.training:
        raise ValueError("Fold only in eval mode")
    layers = []
    for layer in model.bev_encoder:
        if isinstance(layer, nn.BatchNorm2d):
            layers[-1] = fuse_conv_bn_eval(layers[-1], layer)
        else:
            layers.append(layer)
    model.bev_encoder = nn.Sequential(*layers).eval()


def training_weights(counts):
    if not counts.sum():
        raise ValueError("No known training labels")
    return np.sqrt(max(counts.max(), 1) / np.maximum(counts, 1)).clip(1, 10)


def train_export(spec, dataset, output, epochs=3, batch=4, device="cuda", seed=42, *, bev_bn=False):
    import torch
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
    weights=training_weights(counts)
    class_weights=torch.tensor(weights,dtype=torch.float32,device=device)
    model=training_model(spec,lut,bev_bn).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    def epoch(items,training):
        model.train(training);total=0.;count=0
        totals = {}
        updates = 0
        with torch.set_grad_enabled(training):
            for x,y,d in DataLoader(DS(items),batch_size=batch,shuffle=training):
                x,y,d=x.to(device),y.to(device),d.to(device)
                if not (y != 255).any():
                    continue
                terms = loss_terms(*model(x), y, d, class_weights)
                loss = sum(terms.values())
                for key, value in terms.items():
                    totals[key] = totals.get(key, 0.) + value.detach() * len(x)
                if training:
                    optimizer.zero_grad();loss.backward();optimizer.step();updates+=1
                total+=loss.item()*len(x);count+=len(x)
        if not count or not np.isfinite(total):raise ValueError("Invalid epoch")
        return total/count, {k: v.item()/count for k,v in totals.items()}, updates
    best=float("inf");history=[];steps=0
    for e in range(epochs):
        tr,tr_terms,updates=epoch(train,True)
        va,va_terms,_=epoch(valid,False)
        steps+=updates
        history.append({"epoch":e+1,"train_loss":tr,"validation_loss":va,
                        "train_terms":tr_terms,"validation_terms":va_terms,"steps":steps})
        if va<best:
            best=va;best_epoch=e+1
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    if bev_bn:
        fold_bev_bn(model)
    torch.save(model.state_dict(),output/"weights.pt")
    dummy=torch.zeros(1,spec.cameras,3,spec.image_h,spec.image_w,device=device)
    torch.onnx.export(model,dummy,str(output/"model.onnx"),input_names=["image"],output_names=["logits","distance"],opset_version=17,dynamo=False)
    (output/"training.json").write_text(json.dumps({"history":history,"best_epoch":best_epoch,"bev_bn":bev_bn,"design":spec.as_dict(),"device":device,"seed":seed,"class_counts":counts.tolist(),"class_weights":weights.tolist(),"distance_scale_m":30.0},indent=2))
    return output/"model.onnx"

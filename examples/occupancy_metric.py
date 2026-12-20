"""Example only: replace with actual BEV task metric. Score in [0,1]."""
import numpy as np
def score(outputs, labels):
    pred=outputs["logits"].argmax(axis=1)
    gt=labels["mask"]
    if gt.shape!=pred.shape: raise ValueError("Ground truth shape mismatch")
    # Macro IoU over classes present in GT or prediction; per-frame score.
    vals=[]
    valid=gt!=255
    for c in range(outputs["logits"].shape[1]):
        a=(pred==c)&valid;b=(gt==c)&valid
        union=np.count_nonzero(a|b)
        if union: vals.append(np.count_nonzero(a&b)/union)
    if not vals: raise ValueError("Empty ground truth")
    return float(np.mean(vals))

"""Fixed CPU comparison and train-only probes for the December BEV sample."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from maxops.budget import estimate
from maxops.design import Design, build_model
from maxops.evaluate import Evaluator
from maxops.train import (check_splits, files, loss_terms, train_export,
                          training_model, training_weights)

ROOT = Path(__file__).resolve().parents[1]


def batch(paths):
    samples = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            samples.append((z["image"].reshape(1, 3, 64, 96),
                            z["gt__mask"].reshape(32, 32),
                            z["gt__distance"].reshape(32, 32)))
    x, y, d = [torch.from_numpy(np.stack(a)) for a in zip(*samples)]
    return x.float(), y.long(), d.float()


def describe(logits, distance, y, d, weights):
    """Binary occupancy only. Rows are GT, columns predictions. Ignore 255."""
    valid = y != 255
    pred = logits.argmax(1)
    p = logits.softmax(1)[:, 1]
    matrix = torch.bincount(2*y[valid] + pred[valid], minlength=4).view(2, 2)
    (tn, fp), (fn, tp) = matrix.tolist()
    groups = {}
    for c in (0, 1):
        values = p[y == c]
        if values.numel():
            groups[str(c)] = {"mean": values.mean().item(),
                              "p05_p50_p95": np.percentile(values.numpy(), [5, 50, 95]).tolist()}
    terms = loss_terms(logits, distance, y, d, weights)
    return {"confusion": matrix.tolist(), "unknown": int((~valid).sum()),
            "predicted_known": [tn+fn, fp+tp], "p_fg_by_gt": groups,
            "iou": tp/(tp+fp+fn) if tp+fp+fn else None,
            "recall": tp/(tp+fn) if tp+fn else None,
            "loss_terms": {k: v.item() for k, v in terms.items()}}


def probe(dataset, count, recipe, omit=(), steps=(30, 100, 300)):
    # No validation, checkpoint selection or export. Always inspect the final
    # state at each requested step, using only the requested training frames.
    paths = files(dataset/"train")[:count]
    if len(paths) != count:
        raise ValueError("Missing training frames")
    x, y, d = batch(paths)
    counts = torch.bincount(y[y != 255], minlength=2).numpy()
    weights = torch.tensor(training_weights(counts), dtype=torch.float32)
    if recipe == "unweighted":
        weights = torch.ones_like(weights)
    lut = np.load(dataset/"lut.npy", allow_pickle=False)
    torch.manual_seed(42)
    model = training_model(Design(), lut, recipe in ("bn", "fixed"))
    if recipe == "bn":
        torch.manual_seed(42)
        model.distance.load_state_dict(build_model(Design(), lut).distance.state_dict())
    elif recipe == "zero":
        torch.nn.init.zeros_(model.distance[0].weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = {}
    for step in range(1, max(steps)+1):
        model.train()
        optimizer.zero_grad()
        terms = loss_terms(*model(x), y, d, weights)
        sum(v for k, v in terms.items() if k not in omit).backward()
        optimizer.step()
        if step in steps:
            model.eval()
            with torch.no_grad():
                out[step] = describe(*model(x), y, d, weights)
    return out


def probes(dataset):
    result = {}
    for recipe in ("base", "fixed"):
        result["one_"+recipe] = probe(dataset, 1, recipe)
        result["two_"+recipe] = probe(dataset, 2, recipe, steps=(30, 100))
    for recipe in ("bn", "zero", "unweighted"):
        result["two_"+recipe] = probe(dataset, 2, recipe, steps=(30,))
    for omit in (("range_loss",), ("half_dice_loss",), ("half_dice_loss", "range_loss")):
        result["two_base_without_" + "_".join(omit)] = probe(dataset, 2, "base", omit, (30,))
    return result


@torch.no_grad()
def score(folder, spec, lut, cfg, paths):
    import onnx
    import onnxruntime as ort
    graph = onnx.load(folder/"model.onnx")
    onnx.checker.check_model(graph)
    ops = [n.op_type for n in graph.graph.node]
    if "BatchNormalization" in ops:
        raise RuntimeError("Unexpected deployment normalization")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(folder/"model.onnx"), opts, providers=["CPUExecutionProvider"])
    model = build_model(spec, lut)
    model.load_state_dict(torch.load(folder/"weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    meta = json.loads((folder/"training.json").read_text())
    weights = torch.tensor(meta["class_weights"], dtype=torch.float32)
    result = {"best_epoch": meta["best_epoch"], "conv_nodes": ops.count("Conv"),
              "max_abs_error": [0., 0.], "class_counts": meta["class_counts"]}
    for split, items in paths.items():
        x, y, d = batch(items)
        evaluator = Evaluator(cfg["evaluation"])
        outputs = []
        for i, image in enumerate(x):
            a = image[None]
            pred = session.run(None, {"image": a.numpy()})
            for j, (actual, expected) in enumerate(zip(pred, model(a))):
                np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)
                error = float(np.abs(actual - expected.numpy()).max())
                result["max_abs_error"][j] = max(result["max_abs_error"][j], error)
            evaluator.add(dict(zip(("logits", "distance"), pred)),
                          {"mask": y[i].numpy(), "distance": d[i].numpy()})
            outputs.append(pred)
        logits, distance = [torch.from_numpy(np.concatenate(a)) for a in zip(*outputs)]
        report = evaluator.report()
        result[split] = dict(describe(logits, distance, y, d, weights),
                             rmse_m=report["overall"]["distance"]["all"]["rmse_m"],
                             frames=len(items), passed=report["pass"], failures=report["failures"])
    return result


def compare(dataset, output, synthetic=False, longer=False):
    cfg = json.loads((ROOT/"configs/pipeline.json").read_text())
    lut = np.load(dataset/"lut.npy", allow_pickle=False)
    paths = {s: files(dataset/s) for s in ("train", "validation", "eval")}
    if not synthetic:
        for split, scene in (("train", "001"), ("validation", "002"), ("eval", "004")):
            if [p.stem for p in paths[split]] != [scene+"-00", scene+"-20"]:
                raise ValueError(f"Unexpected smoke sample in {split}")
    check_splits(*paths.values())
    paths["eval"] = paths["eval"][:8 if synthetic else 2]
    results = {}
    jobs = [(42, w) for w in (16, 8, 24)]
    if not synthetic and not longer:
        jobs.extend([(43, 16), (44, 16)])
    for seed, width in jobs:
        spec = Design(width=width)
        budget = estimate(spec, len(lut), **cfg["budget"])
        if not budget["pass"] or budget["peak_tops"] > 3:
            raise ValueError("Budget exceeded")
        for fixed in ((False,) if longer else (False, True)):
            key = f"{seed}-{width}-{int(fixed)}"
            folder = output/key
            epochs = 100 if longer else (20 if synthetic else 30)
            train_export(spec, dataset, folder, epochs,
                         8 if synthetic else 2, "cpu", seed, bev_bn=fixed)
            results[key] = dict(score(folder, spec, lut, cfg, paths),
                                budget=budget, seed=seed, width=width, bev_bn=fixed)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["probes", "panda", "synthetic", "longer"])
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = (probes(args.dataset) if args.mode == "probes"
              else compare(args.dataset, args.output, args.mode == "synthetic", args.mode == "longer"))
    (args.output/"report.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")

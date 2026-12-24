"""Rebuild six public smoke frames. No calibration or holdout access."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from examples.pandaset_points import decode
from maxops.pandaset import camera_basis, convert, rotation, world_to_ego

SCENES = {"train": "001", "validation": "002", "eval": "004"}
FRAMES = (0, 20)


def audit(source, dataset, output):
    meta = json.loads((Path(__file__).resolve().parents[1]/"docs/pandaset_sample.json").read_text())
    checked = 0
    for name, digest in meta["sha256"].items():
        if name.split("/")[0] in SCENES.values():
            if hashlib.sha256((source/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Source mismatch: {name}")
            checked += 1
    if checked != 21:
        raise ValueError("Incomplete smoke manifest")
    original, fitted = output/"original", output/"fitted"
    convert(source, original, SCENES, FRAMES)
    alt = convert(source, fitted, SCENES, FRAMES, fit_road=True)
    lut = np.load(dataset/"lut.npy")
    for root in (original, fitted):
        np.testing.assert_array_equal(lut, np.load(root/"lut.npy"))
    first = source/"001/camera/front_camera/poses.json"
    basis = camera_basis(json.loads(first.read_text())[0])
    # Independent pinhole calculation at the grid centres in the declared
    # coordinate order. Check every LUT entry including field-of-view edges.
    rows, cols = np.indices((32, 32))
    xyz = np.stack((rows+2.5, cols-15.5, rows*0.-2.), axis=-1)
    result = []
    for item in alt:
        split, scene, f = item["split"], item["scene"], item["frame"]
        name = f"{scene}-{f:02}.npz"
        camera = source/scene/"camera/front_camera"
        pose = json.loads((camera/"poses.json").read_text())[f]
        intr = json.loads((camera/"intrinsics.json").read_text())
        with Image.open(camera/f"{f:02}.jpg") as im:
            scale = np.array([96/im.width, 64/im.height])
        position = np.array([pose["position"][k] for k in "xyz"])
        world = (xyz @ basis) @ rotation(pose).T + position
        np.testing.assert_allclose(world_to_ego(world.reshape(-1, 3), pose, basis, 2),
                                   (xyz+[0, 0, 2]).reshape(-1, 3), atol=1e-8)
        cam = (world-position) @ np.linalg.inv(rotation(pose).T)
        uv = (cam[..., :2]/cam[..., 2:] * [intr["fx"], intr["fy"]] +
              [intr["cx"], intr["cy"]]) * scale
        visible = (cam[..., 2] > 0) & ((uv >= 0) & (uv < [96, 64])).all(-1)
        np.testing.assert_array_equal(visible, lut[0, :, :, 0] == 0)
        np.testing.assert_array_equal(np.floor(uv[visible]), lut[0][visible][:, [2, 1]])
        with np.load(dataset/split/name) as archive, np.load(original/split/name) as regen:
            for key in ("image", "gt__mask", "gt__distance"):
                np.testing.assert_array_equal(archive[key], regen[key])
            mask, dist = archive["gt__mask"], archive["gt__distance"]
        known = mask != 255
        if (known & ~visible).any() or not np.array_equal(np.isfinite(dist), mask == 1):
            raise ValueError("Visibility or range mismatch")
        # Multiple BEV cells can sample one feature at stride 2.
        features, ids = np.unique(lut[0][known, 1:]//2, axis=0, return_inverse=True)
        labels = mask[known]
        mixed = np.intersect1d(ids[labels == 0], ids[labels == 1])
        lidar = source/scene/"lidar"
        points = decode(lidar/f"{f:02}.pkl.gz")
        np.testing.assert_array_equal(points, np.load(lidar/f"{f:02}.npy"))
        x, y, z = world_to_ego(points, pose, basis, 2).T
        # Select the nearest obstacle return for each positive cell via an
        # independent grouping, verify the target range and project this actual
        # point (not a synthetic ground centre) directly from world coordinates.
        valid_obj = ((x >= 2) & (x < 34) & (y >= -16) & (y < 16) &
                     (z >= .25) & (z <= 3.))
        ix = np.flatnonzero(valid_obj)
        rr, cc = np.floor(x[ix]-2).astype(int), np.floor(y[ix]+16).astype(int)
        ranges = np.hypot(x[ix], y[ix])
        nearest = np.full((32, 32), np.inf)
        np.minimum.at(nearest, (rr, cc), ranges)
        np.testing.assert_array_equal(visible & np.isfinite(nearest), mask == 1)
        np.testing.assert_allclose(nearest[mask == 1], dist[mask == 1], rtol=1e-6)
        sel = (ranges == nearest[rr, cc]) & visible[rr, cc]
        camera_points = (points[ix[sel]]-position) @ np.linalg.inv(rotation(pose).T)
        pixels = ((camera_points[:, :2]/camera_points[:, 2:] * [intr["fx"], intr["fy"]]
                   + [intr["cx"], intr["cy"]]) * scale)
        displacement = np.linalg.norm(pixels - uv[rr[sel], cc[sel]], axis=-1)
        inside = ((pixels >= 0) & (pixels < [96, 64])).all(axis=1)
        corridor = (x >= 14) & (x < 26) & (abs(y) < 2)
        with np.load(fitted/split/name) as zf:
            new = zf["gt__mask"]
        cross = [[int(((mask == a) & (new == b)).sum()) for b in (0, 1, 255)]
                 for a in (0, 1, 255)]
        result.append(dict(frame=name, known=int(known.sum()), visible=int(visible.sum()),
                           unique_features=len(features), mixed_features=len(mixed),
                           cells_at_mixed_features=int(np.isin(ids, mixed).sum()),
                           nearest_return_count=len(pixels), outside_image=int((~inside).sum()),
                           centre_to_return_px_p50_p95=np.percentile(displacement, [50, 95]).tolist(),
                           centre_points=int(corridor.sum()),
                           centre_z_p10_p50_p90_m=np.percentile(z[corridor], [10, 50, 90]).tolist(),
                           original_to_fitted_0_1_255=cross, plane=item["road_plane_abc"]))
    return {"source_files_verified": checked, "frames": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dataset", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = audit(args.source, args.dataset, args.output)
    (args.output/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

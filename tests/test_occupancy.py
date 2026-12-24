"""Regression tests independent of the private working directory or raw data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from maxops.budget import estimate
from maxops.design import Design, build_model
from maxops.evaluate import Evaluator
from maxops.lidar import rasterize
from maxops.pandaset import (camera_basis, convert, project_lut, relative_height,
                             road_plane, world_to_ego)
from maxops.train import fold_bev_bn, loss_terms, training_model, training_weights


class TestTeacher(unittest.TestCase):
    def test_known_pose_signed_axes_and_lut(self):
        pose = {"heading": dict(w=.5, x=-.5, y=.5, z=-.5),
                "position": dict(x=10, y=20, z=2)}
        basis = camera_basis(pose)
        grid = (3., 5., -1., 1., 1, 2)
        # Forward 4 m, left 0.5 m must map left of centre and to column 1.
        points = world_to_ego([[14, 20.5, .8], [14, 19.5, 0]], pose, basis, 2)
        mask, dist = rasterize(points, np.eye(4), grid)
        np.testing.assert_array_equal(mask, [[0, 1]])
        self.assertAlmostEqual(dist[0, 1], np.hypot(4, .5), places=5)
        intr = dict(fx=32, fy=32, cx=32, cy=12)
        lut = project_lut(basis, 2, intr, (40, 64), (20, 32), grid)
        np.testing.assert_array_equal(lut[0, 0], [[0, 14, 18], [0, 14, 14]])
        intr["cy"] = 39
        self.assertTrue((project_lut(basis, 2, intr, (40, 64), (20, 32), grid)[..., 0] == -1).all())

    def test_road_slope_obstacles_unknown_and_range(self):
        x, y = np.meshgrid(np.arange(8.1, 31.9, .25), np.arange(-3.9, 3.9, .25))
        z = .012*x - .01*y + .1
        road = np.stack((x, y, z), -1).reshape(-1, 3)
        obstacle = [22.5, .5, .012*22.5-.005+.1+.7]
        cloud = np.vstack([road, obstacle])
        plane = road_plane(cloud)
        np.testing.assert_allclose(plane, [.012, -.01, .1], atol=1e-9)
        corrected = relative_height(cloud, plane)
        np.testing.assert_array_equal(corrected[:, :2], cloud[:, :2])
        grid = (2., 34., -16., 16., 32, 32)
        old, _ = rasterize(cloud, np.eye(4), grid)
        mask, distance = rasterize(corrected, np.eye(4), grid)
        self.assertEqual(old[19, 16], 1)
        self.assertEqual(mask[19, 16], 0)
        self.assertEqual(mask[20, 16], 1)
        self.assertAlmostEqual(distance[20, 16], np.hypot(22.5, .5), places=5)
        self.assertEqual(mask[0, 0], 255)
        np.testing.assert_array_equal(np.isfinite(distance), mask == 1)
        with self.assertRaises(ValueError):
            road_plane(cloud[:5])

    def test_teacher_needs_training_anchor_and_separate_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "training scene"):
                convert(tmp, tmp, {"eval": "004"})
            with self.assertRaisesRegex(ValueError, "reused"):
                convert(tmp, tmp, {"train": "001", "holdout": "001"})
            (Path(tmp)/"lut.npy").touch()
            with self.assertRaisesRegex(ValueError, "fresh"):
                convert(tmp, tmp, {"train": "001"}, fit_road=True)

    def test_gate_still_rejects_two_perfect_frames(self):
        cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/pipeline.json").read_text())
        gate = Evaluator(cfg["evaluation"])
        for _ in range(2):
            gate.add({"logits": np.array([[[[0, 0]], [[1, 1]]]]), "distance": np.ones((1, 1, 1, 2))},
                     {"mask": np.ones((1, 2), int), "distance": np.ones((1, 2))})
        self.assertFalse(gate.report()["pass"])
        self.assertIn("overall: frames", gate.report()["failures"])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class TestTraining(unittest.TestCase):
    def test_loss_masking_and_gradients(self):
        import torch
        logits = torch.zeros((1, 2, 1, 4), requires_grad=True)
        dist = torch.ones((1, 1, 1, 4), requires_grad=True)
        y = torch.tensor([[[0, 1, 255, 1]]])
        d = torch.tensor([[[20., 31., 100., float("nan")]]])
        weights = torch.tensor([1., 2.])
        terms = loss_terms(logits, dist, y, d, weights)
        self.assertAlmostEqual(terms["ce"].item(), np.log(2), places=6)
        self.assertAlmostEqual(terms["half_dice_loss"].item(), .5*(1-3/4.5), places=6)
        self.assertAlmostEqual(terms["range_loss"].item(), .5, places=6)
        sum(terms.values()).backward()
        self.assertEqual(logits.grad[..., 2].abs().sum().item(), 0)
        self.assertLess(logits.grad[0, 1, 0, 1], 0)
        self.assertGreater(logits.grad[0, 1, 0, 0], 0)
        self.assertEqual(dist.grad.nonzero().tolist(), [[0, 0, 0, 1]])
        with self.assertRaises(ValueError):
            loss_terms(logits, dist, y*0+255, d, weights)
        empty = loss_terms(logits, dist, y*0, d, weights)
        self.assertEqual((empty["range_loss"].item(), empty["half_dice_loss"].item()), (0, 0))
        np.testing.assert_allclose(training_weights(np.array([501, 237])), [1, np.sqrt(501/237)])

    def test_fold_preserves_outputs_and_deployment_graph(self):
        import torch
        torch.manual_seed(42)
        for width in (8, 16, 24):
            spec = Design(width=width)
            lut = np.zeros((1, 32, 32, 3), dtype=np.int64)
            lut[:, :4, :, 0] = -1
            m = training_model(spec, lut, True)
            x = torch.rand(2, 1, 3, 64, 96)
            with self.assertRaises(ValueError):
                fold_bev_bn(m)
            _, d = m(x)
            self.assertTrue((d == 15).all())
            with torch.no_grad():
                m.distance[0].weight.fill_(.01)
                expected = m.eval()(x)
                fold_bev_bn(m)
                deployed = build_model(spec, lut).eval()
                deployed.load_state_dict(m.state_dict(), strict=True)
                for a, b in zip(expected, deployed(x)):
                    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
            self.assertTrue(estimate(spec, peak_tops=3, utilization=.5, fps=30)["pass"])

    def test_sparse_single_frame_learns_without_validation(self):
        from examples.diagnose_occupancy import probe
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"train").mkdir()
            r, c = np.indices((32, 32))
            lut = np.stack((0*r, 2*r, 3*c), -1)[None]
            np.save(root/"lut.npy", lut)
            mask = np.where((r < 6) | (r > 24) | (c < 6) | (c > 24), 255,
                            ((c >= 12) & (c <= 17)).astype(int))
            x = np.repeat(np.repeat((mask == 1).astype("f"), 2, 0), 3, 1)
            np.savez(root/"train/frame.npz", image=np.stack([x, x, x])[None, None],
                     gt__mask=mask, gt__distance=np.where(mask == 1, 15., np.nan))
            report = probe(root, 1, "fixed", steps=(50,))[50]
            self.assertGreater(report["iou"], .8)
            self.assertEqual(sum(report["predicted_known"]), 361)
            self.assertEqual(report["unknown"], 663)

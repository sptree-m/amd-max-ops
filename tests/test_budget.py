import unittest
from maxops.design import Design
from maxops.budget import estimate
from maxops.pipeline import summary
class TestBudget(unittest.TestCase):
    def test_budget(self):
        d=Design();a=estimate(d,fps=30,peak_tops=3,utilization=.5)
        self.assertEqual(a["budget_ops_per_frame"],50e9);self.assertGreater(a["ops_per_frame"],2*a["macs"]);self.assertTrue(a["pass"])
        self.assertFalse(estimate(d,peak_tops=1e-8)["pass"])
    def test_selection(self):
        h=[{"status":"ok","npu":{"eligible":True,"score":.7,"p95_ms":1}},{"status":"ok","npu":{"eligible":True,"score":.895,"p95_ms":10}},{"status":"ok","npu":{"eligible":True,"score":.90,"p95_ms":12}}]
        self.assertEqual(summary(h,.9,.01),h[1]);self.assertIsNone(summary(h,None,.01))

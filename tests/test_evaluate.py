import unittest
import numpy as np
from maxops.evaluate import Evaluator
class TestEvaluate(unittest.TestCase):
    def test_perfect_and_missing_group(self):
        gt=np.array([[0,1],[255,1]],dtype=np.uint8);d=np.array([[np.nan,20],[np.nan,40]])
        logits=np.array([[[[5,0],[5,0]],[[0,5],[0,5]]]])
        out={"logits":logits,"distance":np.array([[[[0,20],[0,40]]]])}
        e=Evaluator({"requirements":{"CCRs":{"min_iou":1,"min_frames":1},"night":{"min_frames":1}}})
        e.add(out,{"mask":gt,"distance":d,"scenario":np.array(["CCRs"])})
        r=e.report();self.assertEqual(r["overall"]["iou"],1);self.assertEqual(r["overall"]["distance"]["30-60m"]["mae_m"],0);self.assertFalse(r["pass"])
    def test_failure(self):
        e=Evaluator({"requirements":{"overall":{"min_recall":.9}}})
        e.add({"logits":np.array([[[[3]],[[0]]]]),"distance":np.array([[[[20]]]])},{"mask":np.array([[1]]),"distance":np.array([[30.]])})
        self.assertFalse(e.report()["pass"])

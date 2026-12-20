import sys,unittest,json,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from lab import compare,npu_evidence,admissible,publish
from agent import parse_reply
class TestLab(unittest.TestCase):
    def test_compare(self):
        x=np.arange(5,dtype=float); r,c=compare(x,x);self.assertEqual(r,0);self.assertAlmostEqual(c,1)
        with self.assertRaises(ValueError):compare(x,x[:3])
        with self.assertRaises(ValueError):compare(x,x*np.nan)
    def test_fallback(self):
        self.assertEqual(npu_evidence("Actually running on NPU  3"),"confirmed_log")
        self.assertEqual(npu_evidence("Actually running on NPU  0"),"unverified")
        self.assertEqual(npu_evidence("VitisAIExecutionProvider"),"unverified")
    def test_gate(self):
        base={"score":.8};cfg={"max_nrmse":.1,"min_cos":.99,"max_score_drop":.01}
        r={"status":"ok","npu_evidence":"confirmed_log","max_nrmse":.05,"min_cos":.999,"score":.795,"p95_ms":10}
        self.assertTrue(admissible(r,base,cfg));self.assertFalse(admissible(dict(r,score=.75),base,cfg));self.assertFalse(admissible(dict(r,npu_evidence="unverified"),base,cfg))
        with tempfile.TemporaryDirectory() as t:
            publish(Path(t),[dict(r,trial="a"),dict(r,trial="b",p95_ms=8),dict(r,trial="bad",p95_ms=1,score=.1)],base,cfg)
            self.assertEqual(json.loads((Path(t)/"best.json").read_text())["trial"],"b")
    def test_reply(self):
        x={"reason":"test","precision":"bf16","opt":1,"source":"def rewrite(model): return model"}
        self.assertEqual(parse_reply(json.dumps({"result":json.dumps(x)})),x)
        with self.assertRaises(ValueError):parse_reply(json.dumps({"result":"{}"}))
if __name__=="__main__":unittest.main()

"""Integration contract test with explicitly mocked external GPU/NPU systems."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from maxops.pipeline import cli
from maxops.design import Design
from lab import dump

class TestCampaign(unittest.TestCase):
    def test_end_to_end_mocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);data=p/"data";data.mkdir()
            for i,split in enumerate(("train","validation","eval","calibration","holdout")):
                d=data/split;d.mkdir();np.savez(d/"sample.npz",image=np.array([i],np.float32))
            np.save(data/"lut.npy",np.zeros((1,2,2,3),np.int64))
            dump(p/"design.json",Design().as_dict())
            dump(p/"config.json",{"architecture":"design.json","dataset":"data","queue":"queue","output":"campaigns","rounds":2,"train_timeout_sec":1,"cross_model_iou_drop":.02,"budget":{"fps":30,"peak_tops":3,"utilization":.5},"evaluation":{},"npu":{},"grid":[{"width":8},{"width":24}]})
            def submit(root,spec):return p/str(spec.width)
            def wait(job,timeout):return job/"model.onnx"
            calls=[]
            def evaluate(model,folder,cfg,dataset,precision_opt=None,split="eval"):
                w=int(Path(model).parent.name); calls.append((w,split,precision_opt))
                scores={16:.8,8:.6,24:.79};speed={16:20,8:5,24:10}
                return {"eligible":True,"score":scores[w],"p95_ms":speed[w],"precision":"bf16","opt":1},{"score":.8},"synthetic-test"
            with patch.object(sys,"argv",["pipeline",str(p/"config.json"),"--holdout"]),patch("maxops.pipeline.submit",submit),patch("maxops.pipeline.wait",wait),patch("maxops.pipeline.eval_model",evaluate):
                cli()
            root=next((p/"campaigns").iterdir());best=json.loads((root/"best.json").read_text())
            self.assertEqual(best["design"]["width"],24)
            self.assertEqual(calls[-1],(24,"holdout",("bf16",1)))
            self.assertFalse(json.loads((root/"holdout_result.json").read_text())["used_for_search"])

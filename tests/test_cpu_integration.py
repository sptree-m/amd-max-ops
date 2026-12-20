"""Actual CPU training, ONNX parity, quantization and subprocess smoke tests."""
import importlib.util,json,os,tempfile,unittest
from pathlib import Path
import numpy as np
from lab import input_digest,admissible,npu_evidence,launch,publish
from maxops.design import Design,build_model
from maxops.train import train_export,check_splits
from maxops.evaluate import Evaluator
from maxops.pandaset import rotation,camera_basis,world_to_ego,project_lut

class TestRegression(unittest.TestCase):
    def test_input_overlap_labels_changed(self):
        with tempfile.TemporaryDirectory() as tmp:
            x,y=Path(tmp)/"x.npz",Path(tmp)/"y.npz"
            a=np.ones((1,1,3,8,8),np.float32)
            np.savez(x,image=a,gt__mask=np.zeros(1))
            np.savez_compressed(y,gt__mask=np.ones(1),image=a)
            self.assertEqual(input_digest(x),input_digest(y))
            with self.assertRaises(ValueError):check_splits([x],[y])
            np.savez(y,image=a[0],gt__mask=np.ones(1))
            with self.assertRaises(ValueError):check_splits([x],[y])
    def test_fail_closed(self):
        r={"status":"ok","npu_evidence":"confirmed_log","max_nrmse":.1,"min_cos":.99,"p95_ms":10,"score":.8}
        c={"max_nrmse":.2,"min_cos":.9,"max_score_drop":.1}
        for k in ("score","max_nrmse","min_cos","p95_ms"):
            self.assertFalse(admissible(dict(r,**{k:float("nan")}),{"score":.8},c))
        self.assertFalse(admissible(dict(r,precision="cpu"),{"score":.8},c))
        self.assertEqual(npu_evidence("MAXOPS_DIAGNOSTIC_SESSION_START\nActually running on NPU 5"),"unverified")
        e=Evaluator({})
        with self.assertRaises(ValueError):
            e.add({"logits":np.zeros((1,2,2,2)),"distance":np.zeros((1,1,2,2))},{"mask":np.zeros((2,2),int),"distance":np.zeros((2,2)),"scenario":["overall"]})
    def test_all_background_rejected(self):
        e=Evaluator({})
        logits=np.zeros((1,2,2,2));logits[:,0]=1
        e.add({"logits":logits,"distance":np.zeros((1,1,2,2))},{"mask":np.ones((2,2),int),"distance":np.ones((2,2))})
        self.assertFalse(e.report()["pass"])
        self.assertIn("overall: no true positive detections",e.report()["failures"])
    def test_camera_geometry(self):
        # Camera right = world -Y, down = -Z, forward = +X.
        pose={"heading":{"w":.5,"x":-.5,"y":.5,"z":-.5},"position":{"x":10,"y":20,"z":2}}
        r=rotation(pose);self.assertTrue(np.allclose(r.T@r,np.eye(3)))
        b=camera_basis(pose)
        self.assertTrue(np.allclose(world_to_ego([[12,20,0]],pose,b,2),[[2,0,0]]))
        lut=project_lut(b,2,{"fx":10,"fy":10,"cx":10,"cy":10},(20,20),(20,20),(3,5,-1,1,2,2))
        self.assertEqual(lut.shape,(1,2,2,3));self.assertTrue((lut[...,0]==0).all())

@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("torch","onnx","onnxruntime")),"CPU integration deps not installed")
class TestActualCPU(unittest.TestCase):
    def test_train_export_and_qdq(self):
        import torch,onnx,onnxruntime as ort
        from onnxruntime.quantization import CalibrationDataReader,quantize_static,QuantFormat,QuantType
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d=Design(image_h=8,image_w=8,bev_h=4,bev_w=4,width=8,encoder_blocks=1,bev_blocks=1)
            y,x=np.indices((4,4));lut=np.stack([y*0,y*2,x*2],-1)[None];np.save(root/"lut.npy",lut)
            rng=np.random.default_rng(42)
            for split in ("train","validation","calibration","eval"):
                (root/split).mkdir()
                for i in range(3):
                    a=rng.random((1,1,3,8,8),dtype=np.float32)
                    mask=(a[0,0,0,y*2,x*2]>.5).astype(np.int64)
                    np.savez(root/split/f"{i}.npz",image=a,gt__mask=mask,gt__distance=np.where(mask,5.,np.nan).astype(np.float32))
            model=train_export(d,root,root/"model",epochs=2,batch=2,device="cpu")
            onnx.checker.check_model(str(model))
            m=build_model(d,lut);m.load_state_dict(torch.load(root/"model/weights.pt",weights_only=True));m.eval()
            sample=root/"eval/0.npz"
            with np.load(sample) as z:a=z["image"]
            so=ort.SessionOptions();so.intra_op_num_threads=2
            sess=ort.InferenceSession(str(model),sess_options=so,providers=["CPUExecutionProvider"])
            with torch.no_grad():expected=m(torch.from_numpy(a))
            for ref,actual in zip(expected,sess.run(None,{"image":a})):
                np.testing.assert_allclose(actual,ref.numpy(),atol=1e-5,rtol=1e-4)
            class Reader(CalibrationDataReader):
                def __init__(self):self.items=iter(sorted((root/"calibration").glob("*.npz")))
                def get_next(self):
                    p=next(self.items,None)
                    if p is None:return None
                    with np.load(p) as z:return {"image":z["image"]}
            q=root/"qdq.onnx"
            quantize_static(str(model),str(q),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8)
            onnx.checker.check_model(str(q))
            qs=ort.InferenceSession(str(q),sess_options=so,providers=["CPUExecutionProvider"])
            for x,y in zip(sess.run(None,{"image":a}),qs.run(None,{"image":a})):
                self.assertEqual(x.shape,y.shape);self.assertTrue(np.isfinite(y).all())
            job=dict(model=str(model),eval=[str(sample)],calibration=[],warmup=1,runs=3,metric=None,evaluation={},opt=0,precision="cpu")
            base=launch(dict(job,trial=str(root/"base"),reference=True),60)
            self.assertEqual(base["status"],"ok")
            repeat=launch(dict(job,trial=str(root/"repeat"),reference=False,refdir=str(root/"base")),60)
            self.assertEqual(repeat["status"],"ok");self.assertEqual(repeat["max_nrmse"],0);self.assertEqual(repeat["npu_evidence"],"not_applicable")

import importlib.util,unittest
import numpy as np
from maxops.design import Design,build_model
@unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch not installed")
class TestTorch(unittest.TestCase):
    def test_static_shape(self):
        import torch
        d=Design(cameras=2,image_h=8,image_w=9,bev_h=2,bev_w=3,width=8)
        lut=np.zeros((2,2,3,3),dtype=np.int64);lut[1,:,:,0]=1
        model=build_model(d,lut)
        logits,distance=model(torch.zeros(2,2,3,8,9))
        self.assertEqual(tuple(logits.shape),(2,2,2,3))
        self.assertEqual(tuple(distance.shape),(2,1,2,3))
        (logits.mean()+distance.mean()).backward()

import unittest
import numpy as np
from maxops.lidar import rasterize
class TestLidar(unittest.TestCase):
    def test_unknown_obstacle_and_ground(self):
        p=[[1.1,.1,0],[1.2,.2,.7],[1.3,.2,.8],[2.1,.1,0],[99,0,.3]]
        m,d=rasterize(p,np.eye(4),(0,4,0,4,4,4))
        self.assertEqual(m[1,0],1);self.assertEqual(m[2,0],0);self.assertEqual(m[0,0],255)
        self.assertAlmostEqual(float(d[1,0]),np.hypot(1.2,.2),places=5);self.assertTrue(np.isnan(d[2,0]))
    def test_transform(self):
        t=np.eye(4);t[0,3]=1
        m,_=rasterize([[.1,.1,.5]],t,(0,4,0,4,4,4))
        self.assertEqual(m[1,0],1)

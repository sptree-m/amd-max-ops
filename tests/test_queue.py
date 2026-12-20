import unittest,tempfile,json
from pathlib import Path
from maxops.queue import submit,claim,wait
from maxops.design import Design
from lab import dump
class TestQueue(unittest.TestCase):
    def test_claim_once(self):
        with tempfile.TemporaryDirectory() as t:
            j=submit(t,Design());self.assertEqual(claim(t),j);self.assertIsNone(claim(t))
            dump(j/"state.json",{"state":"failed","error":"test"})
            with self.assertRaises(RuntimeError):wait(j,1)
    def test_done(self):
        with tempfile.TemporaryDirectory() as t:
            j=submit(t,Design());claim(t);(j/"artifacts").mkdir();(j/"artifacts/model.onnx").touch()
            dump(j/"state.json",{"state":"done"});self.assertEqual(wait(j,1),j/"artifacts/model.onnx")

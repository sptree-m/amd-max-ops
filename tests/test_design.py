import unittest
from maxops.design import Design,merge_candidate
class TestDesign(unittest.TestCase):
    def test_valid(self):
        b=Design.from_dict({}); self.assertEqual(merge_candidate(b,{"width":32}).width,32)
    def test_invariant(self):
        with self.assertRaises(ValueError):merge_candidate(Design(),{"classes":3})
        with self.assertRaises(ValueError):Design.from_dict({"width":1024})
        with self.assertRaises(ValueError):Design.from_dict({"stride":True})

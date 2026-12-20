import gzip,tempfile,unittest
from pathlib import Path
from examples.pandaset_points import decode
class TestDecoder(unittest.TestCase):
    def test_unsupported_pickle_not_executed(self):
        import pickle
        class Dangerous:
            def __reduce__(self):
                return (exec,("raise RuntimeError('must not execute')",))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad.gz"
            with gzip.open(p,"wb") as f:f.write(pickle.dumps(Dangerous()))
            with self.assertRaises(ValueError):decode(p)

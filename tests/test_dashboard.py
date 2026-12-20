import tempfile,threading,unittest,urllib.request,json
from pathlib import Path
from maxops.dashboard import serve,snapshot
from lab import dump
class TestDashboard(unittest.TestCase):
    def test_http(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);name="20261220-120000-123";p=root/name;p.mkdir();dump(p/"history.json",[{"trial":0,"status":"ok","npu":{"p95_ms":5}}])
            s=serve(root,0);th=threading.Thread(target=s.serve_forever,daemon=True);th.start()
            try:
                base=f"http://127.0.0.1:{s.server_port}"
                self.assertEqual(json.load(urllib.request.urlopen(base+"/api/campaigns")),[name])
                self.assertEqual(json.load(urllib.request.urlopen(base+"/api/state?campaign="+name))["trials"][0]["p95"],5)
                self.assertIn(b"AMD Max Ops",urllib.request.urlopen(base+"/").read())
                with self.assertRaises(ValueError):snapshot(root,"../")
            finally:s.shutdown();s.server_close();th.join()

    def test_cpu_debug_not_npu_best(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);name="20261220-120000-123";p=root/name;p.mkdir()
            r={"trial":0,"cpu":{"p95_ms":5,"precision":"cpu"},"status":"cpu_debug_ok"}
            dump(p/"config.json",{"cpu_only":True});dump(p/"history.json",[r])
            dump(p/"best.json",None);dump(p/"cpu_debug_best.json",r)
            s=snapshot(root,name)
            self.assertIsNone(s["best"]);self.assertFalse(s["cpu_debug_best"]["eligible"])
            self.assertEqual(s["mode"],"cpu_debug")

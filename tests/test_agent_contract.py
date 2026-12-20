import json,os,subprocess,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
from maxops.design import Design,propose
from lab import run_cmd
class TestAgentContract(unittest.TestCase):
    def test_cli_contract(self):
        env={"ANTHROPIC_BASE_URL":"http://example.invalid","ANTHROPIC_MODEL":"qwen"}
        def invoke(cmd,**kwargs):
            self.assertIn("--bare",cmd);self.assertEqual(cmd[cmd.index("--tools")+1],"")
            self.assertEqual(cmd[cmd.index("--model")+1],"qwen")
            self.assertNotIn("PRIVATE_RAW_IMAGE",kwargs["input"])
            return subprocess.CompletedProcess(cmd,0,json.dumps({"result":json.dumps({"changes":{"width":8},"reason":"test"})}),"")
        with patch.dict(os.environ,env),patch("maxops.design.subprocess.run",invoke):
            d,reason=propose(Design(),[{"score":.8}]);self.assertEqual(d.width,8)
        with patch.dict(os.environ,env),patch("maxops.design.subprocess.run",return_value=subprocess.CompletedProcess([],0,'{"result":"invalid"}',"")):
            with self.assertRaises(ValueError):propose(Design(),[])
    def test_timeout(self):
        import sys
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(TimeoutError):run_cmd([sys.executable,"-c","import time; time.sleep(30)"],Path(t),Path(t)/"log",.1)

import importlib.util, resource
import onnx
resource.setrlimit(resource.RLIMIT_CPU,(240,240))
resource.setrlimit(resource.RLIMIT_FSIZE,(2*1024**3,2*1024**3))
resource.setrlimit(resource.RLIMIT_NOFILE,(128,128))
s=importlib.util.spec_from_file_location("rewrite","/rewrite.py")
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
model=onnx.load("/input.onnx")
candidate=m.rewrite(model)
from onnx.external_data_helper import _get_all_tensors
if any(t.data_location == onnx.TensorProto.EXTERNAL or t.external_data for t in _get_all_tensors(candidate)):
    raise ValueError("External tensor data is disallowed")
onnx.checker.check_model(candidate)
# Serialize without external references.
onnx.save_model(candidate,"/output/candidate.onnx",save_as_external_data=False)

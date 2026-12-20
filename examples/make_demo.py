"""Small synthetic camera->BEV model: validates harness, NOT real perception."""
import pathlib,numpy as np,onnx
from onnx import helper as h, TensorProto as T, numpy_helper as nh
root=pathlib.Path(__file__).resolve().parent/"demo"
root.mkdir(exist_ok=True)
rng=np.random.default_rng(42)
def const(name,x): return nh.from_array(np.asarray(x),name)
w=rng.normal(0,.1,(8,3,3,3)).astype("float32")
head=rng.normal(0,.1,(3,8,1,1)).astype("float32")
# Camera feature grid 16x24 -> fixed lookup to 16x16 BEV proxy.
ids=np.arange(256,dtype=np.int64)%384
nodes=[h.make_node("Conv",["image","w"],["a"],pads=[1,1,1,1]),h.make_node("Relu",["a"],["f"]),h.make_node("Reshape",["f","flat"],["flat_f"]),h.make_node("Gather",["flat_f","idx"],["proj"],axis=2),h.make_node("Reshape",["proj","bev"],["bev_f"]),h.make_node("Conv",["bev_f","head"],["logits"])]
g=h.make_graph(nodes,"bev-proxy",[h.make_tensor_value_info("image",T.FLOAT,[1,3,16,24])],[h.make_tensor_value_info("logits",T.FLOAT,[1,3,16,16])],[const("w",w),const("head",head),const("flat",np.array([1,8,384],np.int64)),const("idx",ids),const("bev",np.array([1,8,16,16],np.int64))])
m=h.make_model(g,opset_imports=[h.make_opsetid("",17)],ir_version=9);onnx.checker.check_model(m);onnx.save(m,root/"model.onnx")
for name,n in [("calibration",32),("eval",16)]:
    folder=root/name;folder.mkdir(exist_ok=True)
    for i in range(n): np.savez_compressed(folder/f"{i:04}.npz",image=rng.normal(size=(1,3,16,24)).astype("float32"))
print(root)

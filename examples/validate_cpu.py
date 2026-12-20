"""CPU-only ONNX parity and generic ORT INT8 QDQ diagnostics on a dataset.
This intentionally does not use AMD Quark or assert NPU support.
"""
import argparse,json
from pathlib import Path
import numpy as np
from lab import compare,load_sample,dump
from maxops.train import files,check_splits
from maxops.evaluate import Evaluator

def validate(model,dataset,output):
    import onnx,onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader,QuantFormat,QuantType,quantize_static
    dataset=Path(dataset);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cal,ev=files(dataset/"calibration"),files(dataset/"eval")
    check_splits(cal,ev)
    class Reader(CalibrationDataReader):
        def __init__(self):self.rewind()
        def rewind(self):self.iterator=iter(cal)
        def get_next(self):
            p=next(self.iterator,None)
            return None if p is None else load_sample(p)
    onnx.checker.check_model(str(model))
    q=output/"cpu_qdq.onnx"
    quantize_static(str(model),str(q),Reader(),quant_format=QuantFormat.QDQ,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8)
    onnx.checker.check_model(str(q))
    so=ort.SessionOptions();so.intra_op_num_threads=2
    sessions=[ort.InferenceSession(str(m),sess_options=so,providers=["CPUExecutionProvider"]) for m in (model,q)]
    evaluators=[Evaluator({}),Evaluator({})];comparisons=[]
    for p in ev:
        data=load_sample(p)
        with np.load(p,allow_pickle=False) as z:labels={k[4:]:z[k] for k in z.files if k.startswith("gt__")}
        outputs=[]
        for s,e in zip(sessions,evaluators):
            out=dict(zip([o.name for o in s.get_outputs()],s.run(None,data)))
            e.add(out,labels);outputs.append(out)
        for name in outputs[0]:
            nrmse,cos=compare(outputs[0][name],outputs[1][name])
            comparisons.append({"sample":p.name,"output":name,"nrmse":nrmse,"cosine":cos})
    report={"kind":"generic_ort_cpu_qdq_not_amd_int8","calibration_samples":len(cal),"eval_samples":len(ev),"fp32":evaluators[0].report(),"qdq":evaluators[1].report(),"comparisons":comparisons}
    dump(output/"report.json",report)
    return report
def cli():
    p=argparse.ArgumentParser();p.add_argument("model");p.add_argument("dataset");p.add_argument("output");a=p.parse_args()
    print(json.dumps(validate(a.model,a.dataset,a.output),indent=2))
if __name__=="__main__":cli()

"""Shrinks an ONNX submission and re-checks E on all training points.

Modes:
  fp16[kN] - weight matrices (except the first N layers) stored as float16; biases stay float32.
  fp16  - weights stored as float16 initializers, cast back to float32 inside the graph (computation stays float32)
  int8  - onnxruntime dynamic quantization of the MatMul weights (int8 weights + scales)
Usage: python compress_onnx.py <model.onnx|submission.zip> <fp16|int8> <out.onnx> [train_5km.npz]
"""
import os, sys, zipfile, io
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto


def lade(p):
    p = Path(p)
    if p.suffix == ".zip":
        return onnx.load_from_string(zipfile.ZipFile(p).read("model.onnx"))
    return onnx.load(p)


def fp16(m, behalte_erste=0):
    """behalte_erste = k: die Gewichte der ersten k Schichten (in Graph-Reihenfolge der MatMul/Gemm) bleiben float32."""
    g = m.graph; neu_init, casts = [], []
    init_namen = {t.name for t in g.initializer}
    reihenfolge = [i for n in g.node if n.op_type in ("MatMul", "Gemm") for i in n.input if i in init_namen]
    schutz = set(reihenfolge[:behalte_erste])
    for t in list(g.initializer):
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32 and a.size > 16 and t.name not in schutz and a.ndim == 2:
            h = numpy_helper.from_array(a.astype(np.float16), t.name + "_f16")
            neu_init.append(h)
            casts.append(helper.make_node("Cast", [h.name], [t.name], to=TensorProto.FLOAT, name=t.name + "_cast"))
        else:
            neu_init.append(t)
    del g.initializer[:]; g.initializer.extend(neu_init)
    alte = list(g.node); del g.node[:]; g.node.extend(casts + alte)
    return m


def main():
    src, mode, ziel = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    train = sys.argv[4] if len(sys.argv) > 4 else "data/train_5km.npz"
    m = lade(src)
    if mode.startswith("fp16"):  # fp16, fp16k1, fp16k2 ...: erste k Schichten float32
        k = int(mode[5:]) if len(mode) > 4 else 0
        onnx.save(fp16(m, k), ziel)
    elif mode.startswith("int8"):  # int8, int8k1 ...: erste k MatMul/Gemm-Knoten bleiben float32
        from onnxruntime.quantization import quantize_dynamic, QuantType
        k = int(mode[5:]) if len(mode) > 4 else 0
        mm = [n.name for n in m.graph.node if n.op_type in ("MatMul", "Gemm")][:k]
        tmp = ziel.with_suffix(".tmp.onnx"); onnx.save(m, tmp)
        quantize_dynamic(str(tmp), str(ziel), weight_type=QuantType.QInt8, per_channel=True, nodes_to_exclude=mm); tmp.unlink()
    onnx.checker.check_model(str(ziel))
    tr = np.load(train); X = np.c_[tr["lon"], tr["lat"]].astype(np.float32); y = tr["y"]
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    s = ort.InferenceSession(str(ziel), sess_options=so, providers=["CPUExecutionProvider"])
    pred = np.concatenate([s.run(None, {"coords": X[i:i + (1 << 18)]})[0].argmax(1) for i in range(0, len(y), 1 << 18)])
    E = int((pred != y).sum())
    with zipfile.ZipFile(ziel.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as zf:
        zf.write(ziel, arcname="model.onnx")
    mb = ziel.with_suffix(".zip").stat().st_size / 1e6
    print(f"{mode}: {mb:.3f} MB, E = {E:,}, S = MB + E^2 = {mb + E * E:,.1f}")


if __name__ == "__main__":
    main()

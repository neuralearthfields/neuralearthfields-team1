"""Shrinks a finished ONNX submission without touching its weights, plus optional float16 biases.

lossless : shortens all tensor/node names, drops node names, doc strings and value_info. Output must be bitwise
           identical to the original (checked on all training points).
bias16   : additionally stores 1-D float32 initializers (biases, scales) as float16 + Cast, EXCEPT the bias of the
           first layer (it is multiplied by w0 like the first-layer weights). E is re-checked.
Usage: python slim_onnx.py <in.zip|in.onnx> <lossless|bias16> <out.onnx> [train_5km.npz]
"""
import os, sys, zipfile
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper, TensorProto


def lade(p):
    p = Path(p)
    return onnx.load_from_string(zipfile.ZipFile(p).read("model.onnx")) if p.suffix == ".zip" else onnx.load(p)


def kurz(i):
    s = ""
    while True:
        s = "abcdefghijklmnopqrstuvwxyz"[i % 26] + s; i = i // 26 - 1
        if i < 0: return s


def erster_bias(g):
    init = {t.name: t for t in g.initializer}
    for n in g.node:
        if n.op_type in ("MatMul", "Gemm") and any(i in init and list(init[i].dims)[:1] == [3] for i in n.input):
            out = n.output[0]
            for m in g.node:
                if m.op_type == "Add" and out in m.input:
                    return {i for i in m.input if i in init}
            if n.op_type == "Gemm" and len(n.input) > 2:
                return {n.input[2]}
    return set()


def bias16(m):
    g = m.graph; schutz = erster_bias(g); neu, casts = [], []
    print("first-layer bias kept float32:", schutz)
    for t in list(g.initializer):
        a = numpy_helper.to_array(t)
        if a.dtype == np.float32 and a.ndim == 1 and a.size >= 8 and t.name not in schutz:
            h = numpy_helper.from_array(a.astype(np.float16), t.name + "_h")
            neu.append(h); casts.append(helper.make_node("Cast", [h.name], [t.name], to=TensorProto.FLOAT))
        else:
            neu.append(t)
    del g.initializer[:]; g.initializer.extend(neu)
    alt = list(g.node); del g.node[:]; g.node.extend(casts + alt)
    return m


def verlustfrei(m):
    g = m.graph; keep = {"coords", "logits"}; namen = {}
    def nm(x):
        if x == "" or x in keep: return x
        if x not in namen: namen[x] = kurz(len(namen))
        return namen[x]
    for t in g.initializer: t.name = nm(t.name); t.doc_string = ""
    for n in g.node:
        n.name = ""; n.doc_string = ""
        n.input[:] = [nm(i) for i in n.input]; n.output[:] = [nm(o) for o in n.output]
    del g.value_info[:]; g.doc_string = ""; m.doc_string = ""; m.producer_name = ""; m.producer_version = ""
    del m.metadata_props[:]
    return m


def laufe(raw, X):
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    s = ort.InferenceSession(raw, sess_options=so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"coords": X[i:i + (1 << 18)]})[0] for i in range(0, len(X), 1 << 18)])


def main():
    src, mode, ziel = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    tr = np.load(sys.argv[4] if len(sys.argv) > 4 else "data/train_5km.npz")
    X = np.c_[tr["lon"], tr["lat"]].astype(np.float32); y = tr["y"]
    m0 = lade(src); raw0 = m0.SerializeToString()
    m = lade(src)
    if mode == "bias16": m = bias16(m)
    m = verlustfrei(m)
    onnx.checker.check_model(m); onnx.save(m, ziel)
    with zipfile.ZipFile(ziel.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as zf: zf.write(ziel, arcname="model.onnx")
    L0 = laufe(raw0, X); L1 = laufe(ziel.read_bytes(), X)
    E0 = int((L0.argmax(1) != y).sum()); E1 = int((L1.argmax(1) != y).sum())
    top2 = np.sort(L1, 1)[:, -2:]; marge = float((top2[:, 1] - top2[:, 0]).min())
    a = Path(src).stat().st_size if Path(src).suffix == ".zip" else None
    b = ziel.with_suffix(".zip").stat().st_size
    print(f"{mode}: {a:,} -> {b:,} B ({(a - b) if a else 0:,} B saved), logits identical: {np.array_equal(L0, L1)}, "
          f"E before {E0}, E after {E1}, min top-1 margin {marge:.3g}, S = {b/1e6 + E1*E1:.6f}")


if __name__ == "__main__":
    main()

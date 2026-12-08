"""Bit-packed ONNX export of a QAT checkpoint (qat_train.py) and E check with onnxruntime.

Each quantised weight matrix is stored as uint32 words holding floor(32 / b) codes of b bits each and is
unpacked inside the graph (BitShift + BitwiseAnd, opset 18), cast to float32, shifted and multiplied by the
per-column scale, so all arithmetic stays float32 and matches qat_train.py's fake quantisation exactly.
The first layer and all biases/scales stay float32 (or float16 with --halb, re-checked).

    python export_quant.py results_qat/q4_2250k.npz --daten data --aus onnx_quant/q4_2250k
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

OPSET = 18


def packe(codes_u, bits):
    """codes_u: non-negative ints < 2^bits (flat). Returns uint32 words, values per word."""
    je = 32 // bits
    n = len(codes_u)
    pad = (-n) % je
    c = np.concatenate([codes_u.astype(np.uint64), np.zeros(pad, np.uint64)]).reshape(-1, je)
    w = np.zeros(len(c), np.uint64)
    for i in range(je):
        w |= c[:, i] << np.uint64(bits * i)
    return w.astype(np.uint32), je


def baue(npz, meta, halb=False):
    z = np.load(npz)
    L = len({k.split("_")[0] for k in z.files})
    bits_j, art, w0 = meta["bits_j"], meta["art"], float(meta["w0"])
    inits, nodes = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(arr, name))
        return name

    def fl(name, arr):
        """float32 tensor, optionally stored as float16 with a Cast."""
        arr = np.asarray(arr, np.float32)
        if not halb:
            return const(name, arr)
        const(name + "_h", arr.astype(np.float16))
        nodes.append(helper.make_node("Cast", [name + "_h"], [name], to=TensorProto.FLOAT))
        return name

    # coords [N, 2] degrees -> unit vector xyz, same arithmetic as jnp.deg2rad + nef_train.lonlat_xyz
    const("deg", np.array(np.pi / 180, np.float32))
    nodes += [
        helper.make_node("Mul", ["coords", "deg"], ["rad"]),
        helper.make_node("Split", ["rad"], ["lon", "lat"], axis=1, num_outputs=2),
        helper.make_node("Cos", ["lat"], ["clat"]),
        helper.make_node("Cos", ["lon"], ["clon"]),
        helper.make_node("Sin", ["lon"], ["slon"]),
        helper.make_node("Sin", ["lat"], ["z3"]),
        helper.make_node("Mul", ["clat", "clon"], ["x1"]),
        helper.make_node("Mul", ["clat", "slon"], ["x2"]),
        helper.make_node("Concat", ["x1", "x2", "z3"], ["h0"], axis=1),
    ]
    h = "h0"
    for j in range(L):
        W, b = z[f"{j}_W"], z[f"{j}_b"]
        if j == 0 or bits_j[j] >= 32:
            wn = const(f"W{j}", W.astype(np.float32))  # first layer (and float layers) stay float32
        else:
            bits = bits_j[j]
            k = z[f"{j}_k"].astype(np.int64)
            lo = -(2 ** (bits - 1)) if art == "mitte" else -(2 ** (bits - 1) - 1)
            off = 0.5 if art == "mitte" else 0.0
            u = (k - lo).ravel()
            assert u.min() >= 0 and u.max() < 2 ** bits
            words, je = packe(u, bits)
            p = f"L{j}"
            const(p + "_w", words.reshape(-1, 1))
            const(p + "_sh", (np.arange(je, dtype=np.uint32) * bits).reshape(1, je))
            const(p + "_m", np.array(2 ** bits - 1, np.uint32))
            const(p + "_n", np.array([W.size], np.int64))
            const(p + "_z", np.array([0], np.int64))
            const(p + "_form", np.array(W.shape, np.int64))
            const(p + "_flat", np.array([-1], np.int64))
            const(p + "_lo", np.array(lo + off, np.float32))
            s = fl(p + "_s", z[f"{j}_s"].reshape(1, -1))
            nodes += [
                helper.make_node("BitShift", [p + "_w", p + "_sh"], [p + "_a"], direction="RIGHT"),
                helper.make_node("BitwiseAnd", [p + "_a", p + "_m"], [p + "_c"]),
                helper.make_node("Reshape", [p + "_c", p + "_flat"], [p + "_c1"]),
                helper.make_node("Slice", [p + "_c1", p + "_z", p + "_n"], [p + "_c2"]),
                helper.make_node("Cast", [p + "_c2"], [p + "_f"], to=TensorProto.FLOAT),
                helper.make_node("Add", [p + "_f", p + "_lo"], [p + "_k"]),
                helper.make_node("Reshape", [p + "_k", p + "_form"], [p + "_kf"]),
                helper.make_node("Mul", [p + "_kf", s], [f"W{j}"]),
            ]
            wn = f"W{j}"
        bn = fl(f"b{j}", b)
        nodes += [helper.make_node("MatMul", [h, wn], [f"m{j}"])]
        if j == L - 1:
            nodes += [helper.make_node("Add", [f"m{j}", bn], ["logits"])]
        else:
            nodes += [helper.make_node("Add", [f"m{j}", bn], [f"a{j}"])]
            if j == 0:
                const("w0", np.array(w0, np.float32))
                nodes += [helper.make_node("Mul", [f"a{j}", "w0"], [f"a{j}w"])]
                nodes += [helper.make_node("Sin", [f"a{j}w"], [f"h{j + 1}"])]
            else:
                nodes += [helper.make_node("Sin", [f"a{j}"], [f"h{j + 1}"])]
            h = f"h{j + 1}"
    g = helper.make_graph(
        nodes, "nef_quant",
        [helper.make_tensor_value_info("coords", TensorProto.FLOAT, ["batch", 2])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 11])],
        inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", OPSET)], producer_name="nef-team1")
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


def pruefe(onnx_bytes, daten, chunk=1 << 18):
    tr = np.load(f"{daten}/train_5km.npz")
    X = np.c_[tr["lon"], tr["lat"]].astype(np.float32)
    y = tr["y"].astype(np.int64)
    so = ort.SessionOptions()
    sess = ort.InferenceSession(onnx_bytes, so, providers=["CPUExecutionProvider"])
    E, mmin = 0, np.inf
    for i in range(0, len(y), chunk):
        lg = sess.run(["logits"], {"coords": X[i:i + chunk]})[0]
        yy = y[i:i + chunk]
        wahr = lg[np.arange(len(yy)), yy]
        lg[np.arange(len(yy)), yy] = -np.inf
        mg = wahr - lg.max(1)
        E += int((mg <= 0).sum())
        mmin = min(mmin, float(mg.min()))
    return E, mmin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--daten", default="data")
    ap.add_argument("--aus", required=True, help="output stem; writes <aus>.onnx and <aus>.zip")
    ap.add_argument("--halb", action="store_true", help="biases and scales as float16")
    a = ap.parse_args()
    meta = json.loads(Path(a.npz).with_suffix(".json").read_text())
    m = baue(a.npz, meta, a.halb)
    aus = Path(a.aus)
    aus.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, aus.with_suffix(".onnx"))
    with zipfile.ZipFile(aus.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as zf:
        zf.write(aus.with_suffix(".onnx"), arcname="model.onnx")
    mb = aus.with_suffix(".zip").stat().st_size / 1e6
    E, mmin = pruefe(aus.with_suffix(".onnx").read_bytes(), a.daten)
    print(f"{aus.with_suffix('.zip')}: {mb:.4f} MB, E = {E:,}, Marge min {mmin:.4f}, S = {mb + E * E:,.4f}", flush=True)


if __name__ == "__main__":
    main()

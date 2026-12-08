"""ONNX export of a float sine MLP with per-layer mixed precision (result of mixpraez.py) + E check.

Formats per weight matrix: f32 (plain), h16 (float16 + Cast), f<M> (rounded to M mantissa bits; distinct values in a per-layer
codebook, codes bit-packed in uint32 words and looked up with Gather), i<b> (symmetric b-bit integers per
output column, bit-packed, times a float32 scale per column). The first layer is always f32.

    python export_mix.py ckpt.npz --cfg f32,f7,f6,i8,i8,i6,i6,i6,i8 --w0 300 --daten data --aus onnx_mix/a_mix
    python export_mix.py ckpt.npz --mixjson mix_a.json ...      (takes the last configuration of the search)
"""
import argparse
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from export_quant import pruefe


def packe_dicht(u, bits):
    """Contiguous bit stream: value i occupies bits [i*bits, (i+1)*bits) of a little-endian uint32 word array."""
    u = u.astype(np.uint64)
    n = len(u)
    o = np.arange(n, dtype=np.uint64) * np.uint64(bits)
    w = (o >> np.uint64(5)).astype(np.int64)
    sh = o & np.uint64(31)
    worte = np.zeros(int((n * bits + 31) // 32) + 2, np.uint64)
    np.bitwise_or.at(worte, w, (u << sh) & np.uint64(0xFFFFFFFF))
    hoch = (sh + np.uint64(bits)) > np.uint64(32)
    np.bitwise_or.at(worte, w[hoch] + 1, u[hoch] >> (np.uint64(32) - sh[hoch]))
    return worte.astype(np.uint32)
from quant_probe import lade_params, mantisse


def codes_fuer(W, fmt):
    """Returns (codes uint >= 0, bits, codebook float32 or None, column scale or None, offset)."""
    if fmt[0] == "f":
        Wq = mantisse(torch.from_numpy(W), int(fmt[1:])).numpy().astype(np.float32)
        buch, inv = np.unique(Wq, return_inverse=True)
        bits = max(1, math.ceil(math.log2(len(buch))))
        return inv.reshape(W.shape), bits, buch.astype(np.float32), None
    b = int(fmt[1:])
    q = 2 ** (b - 1) - 1
    s = (np.abs(W).max(0, keepdims=True) / q).astype(np.float32)
    k = np.clip(np.round(W / s), -q, q).astype(np.int64)
    return (k + q), b, None, s


def baue(params, cfg, w0, gespeichert=None, halb=False, halb_bias=False):
    inits, nodes = [], []

    def c(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def n(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))
        return outs[0]

    def fl(name, arr):
        """float32 constant, stored as float16 + Cast when halb."""
        arr = np.asarray(arr, np.float32)
        if not halb:
            return c(name, arr)
        c(name + "_h", arr.astype(np.float16))
        return n("Cast", [name + "_h"], [name], to=TensorProto.FLOAT)

    c("deg", np.array(np.pi / 180, np.float32))
    n("Mul", ["coords", "deg"], ["rad"])
    nodes.append(helper.make_node("Split", ["rad"], ["lon", "lat"], axis=1, num_outputs=2))
    n("Cos", ["lat"], ["clat"]); n("Cos", ["lon"], ["clon"]); n("Sin", ["lon"], ["slon"]); n("Sin", ["lat"], ["z3"])
    n("Mul", ["clat", "clon"], ["x1"]); n("Mul", ["clat", "slon"], ["x2"])
    h = n("Concat", ["x1", "x2", "z3"], ["h0"], axis=1)
    L = len(params)
    for j, (W, b) in enumerate(params):
        W = W.numpy().astype(np.float32)
        b = b.numpy().astype(np.float32)
        fmt = cfg[j]
        if fmt == "f32":
            wn = c(f"W{j}", W)
        elif fmt == "h16":  # float16 initializer, cast back to float32 (no codebook)
            c(f"W{j}h", W.astype(np.float16))
            wn = n("Cast", [f"W{j}h"], [f"W{j}"], to=TensorProto.FLOAT)
        else:
            k, bits, buch, s = codes_fuer(W, fmt)
            if fmt[0] == "i" and gespeichert is not None and f"{j}_k" in gespeichert:  # codes saved by the chain
                q = 2 ** (bits - 1) - 1
                k = gespeichert[f"{j}_k"].astype(np.int64) + q
                s = gespeichert[f"{j}_s"].astype(np.float32).reshape(1, -1)
                assert k.min() >= 0 and k.max() <= 2 * q, (j, k.min(), k.max())
            words = packe_dicht(k.ravel().astype(np.int64), bits)
            p = f"L{j}_"
            c(p + "w", words); c(p + "n", np.array(W.size, np.int64)); c(p + "0", np.array(0, np.int64))
            c(p + "1", np.array(1, np.int64)); c(p + "b", np.array(bits, np.int64)); c(p + "32", np.array(32, np.int64))
            c(p + "s32", np.array(32, np.uint64)); c(p + "m", np.array(2 ** bits - 1, np.uint64))
            c(p + "form", np.array(W.shape, np.int64))
            w64 = n("Cast", [p + "w"], [p + "w64"], to=TensorProto.UINT64)
            r = n("Range", [p + "0", p + "n", p + "1"], [p + "r"])
            o = n("Mul", [r, p + "b"], [p + "o"])
            wi = n("Div", [o, p + "32"], [p + "wi"])
            sh = n("Cast", [n("Mod", [o, p + "32"], [p + "sh64"])], [p + "sh"], to=TensorProto.UINT64)
            lo = n("Gather", [w64, wi], [p + "lo"], axis=0)
            hi = n("Gather", [w64, n("Add", [wi, p + "1"], [p + "wi1"])], [p + "hi"], axis=0)
            comb = n("BitwiseOr", [lo, n("BitShift", [hi, p + "s32"], [p + "his"], direction="LEFT")], [p + "comb"])
            a2 = n("BitwiseAnd", [n("BitShift", [comb, sh], [p + "cs"], direction="RIGHT"), p + "m"], [p + "c2"])
            if buch is not None:
                c(p + "buch", buch)
                idx = n("Cast", [a2], [p + "ci"], to=TensorProto.INT64)
                v = n("Gather", [p + "buch", idx], [p + "v"], axis=0)
                wn = n("Reshape", [v, p + "form"], [f"W{j}"])
            else:
                q = 2 ** (bits - 1) - 1
                c(p + "off", np.array(-q, np.float32)); fl(p + "s", s)
                kf = n("Add", [n("Cast", [a2], [p + "cf"], to=TensorProto.FLOAT), p + "off"], [p + "kf"])
                wn = n("Mul", [n("Reshape", [kf, p + "form"], [p + "kr"]), p + "s"], [f"W{j}"])
        if j == 0:
            c(f"b{j}", b)  # first layer stays float32 (multiplied by w0)
        elif halb_bias and not halb:  # biases float16, scales stay float32
            c(f"b{j}_h", b.astype(np.float16))
            n("Cast", [f"b{j}_h"], [f"b{j}"], to=TensorProto.FLOAT)
        else:
            fl(f"b{j}", b)
        a = n("Add", [n("MatMul", [h, wn], [f"m{j}"]), f"b{j}"], ["logits" if j == L - 1 else f"a{j}"])
        if j < L - 1:
            if j == 0:
                c("w0", np.array(w0, np.float32))
                a = n("Mul", [a, "w0"], [f"a{j}w"])
            h = n("Sin", [a], [f"h{j + 1}"])
    g = helper.make_graph(nodes, "nef_mix",
                          [helper.make_tensor_value_info("coords", TensorProto.FLOAT, ["batch", 2])],
                          [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 11])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], producer_name="nef-team1")
    m.ir_version = 9
    onnx.checker.check_model(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--cfg", default="")
    ap.add_argument("--mixjson", default="")
    ap.add_argument("--w0", type=float, default=300.0)
    ap.add_argument("--daten", default="data")
    ap.add_argument("--aus", required=True)
    ap.add_argument("--halb_bias", action="store_true", help="only the biases (except layer 0) as float16")
    ap.add_argument("--halb", action="store_true", help="biases (except layer 0) and column scales as float16")
    a = ap.parse_args()
    cfg = a.cfg.split(",") if a.cfg else json.load(open(a.mixjson))[-1]["cfg"]
    params = lade_params(a.ckpt)
    assert len(cfg) == len(params), (cfg, len(params))
    m = baue(params, cfg, a.w0, np.load(a.ckpt), a.halb, a.halb_bias)
    aus = Path(a.aus)
    aus.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, aus.with_suffix(".onnx"))
    with zipfile.ZipFile(aus.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as zf:
        zf.write(aus.with_suffix(".onnx"), arcname="model.onnx")
    mb = aus.with_suffix(".zip").stat().st_size / 1e6
    E, mmin = pruefe(aus.with_suffix(".onnx").read_bytes(), a.daten)
    print(f"{cfg}\n{aus.with_suffix('.zip')}: {mb:.4f} MB, E = {E:,}, Marge min {mmin:.4f}, S = {mb + E * E:,.4f}", flush=True)


if __name__ == "__main__":
    main()

"""Post-training quantisation probe for memorising sine MLPs (CPU, torch).

For a trained nef_train.py checkpoint (.npz), counts the mistakes E on all 5,504,940 training points when the
weight matrices are rounded to fewer bits, and prints the logit-margin distribution of the float model.
The first layer (3 x W, scaled by w0) stays float32 in every variant: it is tiny and the most sensitive.

    python quant_probe.py ckpt.npz --w0 300 --daten data
"""
import argparse
import time

import numpy as np
import torch

torch.set_num_threads(max(1, torch.get_num_threads()))


def lade_params(p):
    z = np.load(p)
    n = len({k.split("_")[0] for k in z.files})
    return [(torch.from_numpy(z[f"{i}_W"]).float(), torch.from_numpy(z[f"{i}_b"]).float()) for i in range(n)]


def xyz(ll):
    r = torch.deg2rad(ll)
    lon, lat = r[:, 0], r[:, 1]
    return torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], 1)


@torch.no_grad()
def logits(params, w0, X, chunk=1 << 17):
    out = []
    for i in range(0, len(X), chunk):
        h = xyz(X[i:i + chunk])
        for j, (W, b) in enumerate(params[:-1]):
            z = h @ W + b
            if j == 0:
                z = w0 * z
            h = torch.sin(z)
        out.append(h @ params[-1][0] + params[-1][1])
    return torch.cat(out)


def quant(W, bits, clip=1.0, achse=0):
    """Symmetric uniform quantisation per output column (W is [in, out]); returns the de-quantised matrix."""
    if bits >= 32:
        return W
    if bits == 16:
        return W.half().float()
    if bits == -16:
        return W.bfloat16().float()
    q = 2 ** (bits - 1) - 1
    s = W.abs().amax(dim=achse, keepdim=True) * clip / q
    return torch.clamp(torch.round(W / s), -q - (1 if bits > 1 else 0), q) * s


def mantisse(W, m):
    """Round to m mantissa bits, full exponent range (custom float)."""
    e = torch.floor(torch.log2(W.abs().clamp_min(1e-30)))
    st = 2.0 ** (e - m)
    return torch.round(W / st) * st


def kmeans(W, bits, it=25):
    """Per-layer codebook with 2^bits centres (1-d k-means, quantile start)."""
    v = W.flatten()
    c = torch.quantile(v[torch.randperm(len(v))[:200000]], torch.linspace(0.5 / 2 ** bits, 1 - 0.5 / 2 ** bits, 2 ** bits))
    for _ in range(it):
        g = (c[:-1] + c[1:]) / 2
        idx = torch.bucketize(v, g)
        s = torch.zeros_like(c).index_add_(0, idx, v)
        n = torch.zeros_like(c).index_add_(0, idx, torch.ones_like(v))
        c = torch.where(n > 0, s / n.clamp_min(1), c)
    return c[torch.bucketize(v, (c[:-1] + c[1:]) / 2)].reshape(W.shape)


def variante_f(params, f):
    return [(W if j == 0 else f(W), b) for j, (W, b) in enumerate(params)]


def variante(params, bits, clip=1.0, schichten=None, bias16=False):
    neu = []
    for j, (W, b) in enumerate(params):
        if j > 0 and (schichten is None or j in schichten):
            W = quant(W, bits, clip)
        if bias16:
            b = b.half().float()
        neu.append((W, b))
    return neu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--w0", type=float, default=300.0)
    ap.add_argument("--daten", default="data")
    ap.add_argument("--bits", default="16,-16,8,7,6,5,4")
    ap.add_argument("--clips", default="1.0")
    ap.add_argument("--nur_neu", action="store_true")
    ap.add_argument("--einzeln", type=int, default=0, help="bits for a per-layer sensitivity scan (0 = off)")
    a = ap.parse_args()

    tr = np.load(f"{a.daten}/train_5km.npz")
    X = torch.from_numpy(np.c_[tr["lon"], tr["lat"]].astype(np.float32))
    y = torch.from_numpy(tr["y"].astype(np.int64))
    params = lade_params(a.ckpt)
    print(a.ckpt, "Schichten", [tuple(W.shape) for W, _ in params], "P", sum(W.numel() + b.numel() for W, b in params))

    t = time.time()
    L = logits(params, a.w0, X)
    E = int((L.argmax(1) != y).sum())
    top2 = L.topk(2, dim=1).values
    wahr = L.gather(1, y[:, None])[:, 0]
    andere = L.clone()
    andere[torch.arange(len(y)), y] = -1e30
    marge = wahr - andere.max(1).values  # > 0 = correct
    print(f"float32: E = {E}  ({time.time() - t:.0f} s)")
    for g in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        print(f"  Marge < {g}: {int((marge < g).sum()):,}")
    print("  Marge Quantile 0.1/1/10/50 %:", [round(float(torch.quantile(marge[::7], q)), 3) for q in (0.001, 0.01, 0.1, 0.5)])

    for clip in ([] if a.nur_neu else [float(c) for c in a.clips.split(",")]):
        for bits in [int(b) for b in a.bits.split(",")]:
            if bits in (16, -16) and clip != 1.0:
                continue
            t = time.time()
            Lq = logits(variante(params, bits, clip), a.w0, X)
            Eq = int((Lq.argmax(1) != y).sum())
            print(f"bits {bits:>3} clip {clip}: E = {Eq:,}  ({time.time() - t:.0f} s)", flush=True)

    for m in (6, 5, 4, 3, 2):
        Lq = logits(variante_f(params, lambda W: mantisse(W, m)), a.w0, X)
        print(f"Mantisse {m} Bit: E = {int((Lq.argmax(1) != y).sum()):,}", flush=True)
    for b in (8, 6, 5, 4):
        Lq = logits(variante_f(params, lambda W: kmeans(W, b)), a.w0, X)
        print(f"k-Means-Codebuch {b} Bit je Schicht: E = {int((Lq.argmax(1) != y).sum()):,}", flush=True)
    W1 = params[1][0]
    print("Gewichte Schicht 1: std", float(W1.std()), "max", float(W1.abs().max()), "Quantile 50/99/99.9/99.99 % |w|:",
          [round(float(torch.quantile(W1.abs().flatten()[::3], q)), 4) for q in (0.5, 0.99, 0.999, 0.9999)])
    if a.einzeln:
        for j in range(1, len(params)):
            Lq = logits(variante(params, a.einzeln, 1.0, {j}), a.w0, X)
            print(f"nur Schicht {j} mit {a.einzeln} Bit: E = {int((Lq.argmax(1) != y).sum()):,}", flush=True)


if __name__ == "__main__":
    main()

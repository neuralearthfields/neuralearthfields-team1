"""Per-layer mixed-precision search (CPU, no training) for a memorising sine MLP with E = 0.

Each weight matrix (except the float32 first layer) gets one format:
  f<M>  float with M mantissa bits (round to nearest), exponent kept; stored as code into a per-layer codebook
  i<b>  symmetric b-bit integer per output column (scale per column)
Cost of a layer = numel * ceil(log2(#distinct values)) bits (+ codebook / scales), which is exactly what a
codebook export (Gather) or bit-packed integer export stores. Greedy: start with every layer at the safest
format, then repeatedly apply the single cheapest-per-saved-bit downgrade that keeps E = 0 and the minimum
logit margin >= --marge, until nothing more fits.

    python mixpraez.py ckpt.npz --w0 300 --daten data --aus mix_a.json
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from quant_probe import lade_params, logits, mantisse, quant

FORMATE = ["f7", "f6", "f5", "f4", "i8", "i7", "i6", "i5", "i4"]


def wende_an(W, fmt):
    if fmt == "f32":
        return W
    if fmt[0] == "f":
        return mantisse(W, int(fmt[1:]))
    return quant(W, int(fmt[1:]))


def kosten_bits(W, Wq, fmt):
    if fmt == "f32":
        return W.numel() * 32
    if fmt[0] == "i":
        b = int(fmt[1:])
        return W.numel() * b + W.shape[1] * 32
    u = torch.unique(Wq).numel()
    return W.numel() * max(1, math.ceil(math.log2(u))) + u * 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--w0", type=float, default=300.0)
    ap.add_argument("--daten", default="data")
    ap.add_argument("--marge", type=float, default=0.05)
    ap.add_argument("--start", default="f7")
    ap.add_argument("--aus", default="mix.json")
    a = ap.parse_args()
    tr = np.load(f"{a.daten}/train_5km.npz")
    X = torch.from_numpy(np.c_[tr["lon"], tr["lat"]].astype(np.float32))
    y = torch.from_numpy(tr["y"].astype(np.int64))
    params = lade_params(a.ckpt)
    L = len(params)
    ar = torch.arange(len(y))

    def bewerte(cfg):
        p = [(W if j == 0 else wende_an(W, cfg[j]), b) for j, (W, b) in enumerate(params)]
        lg = logits(p, a.w0, X)
        wahr = lg[ar, y].clone()
        lg[ar, y] = -1e30
        m = wahr - lg.max(1).values
        bits = sum(kosten_bits(params[j][0], p[j][0], cfg[j]) for j in range(1, L))
        return int((m <= 0).sum()), float(m.min()), bits

    cfg = ["f32"] + [a.start] * (L - 1)
    t0 = time.time()
    E, mmin, bits = bewerte(cfg)
    rest = sum(W.numel() * 32 + b.numel() * 32 for W, b in params[:1]) + sum(b.numel() * 32 for _, b in params[1:])
    mb = lambda bt: (bt + rest) / 8 / 1e6
    print(f"Start {cfg}: E {E}, Marge min {mmin:.3f}, ~{mb(bits):.3f} MB", flush=True)
    verlauf = [dict(cfg=list(cfg), E=E, marge=mmin, mb=mb(bits))]
    while True:
        kandidaten = []
        for j in range(1, L):
            jetzt = kosten_bits(params[j][0], wende_an(params[j][0], cfg[j]), cfg[j])
            for fam in ([f"f{m}" for m in (7, 6, 5, 4, 3)], [f"i{b}" for b in (8, 7, 6, 5, 4, 3)]):
                for fmt in fam:
                    if fmt == cfg[j]:
                        continue
                    if kosten_bits(params[j][0], wende_an(params[j][0], fmt), fmt) >= jetzt:
                        continue
                    neu = list(cfg)
                    neu[j] = fmt
                    E2, m2, b2 = bewerte(neu)
                    ok = E2 == 0 and m2 >= a.marge
                    print(f"  Schicht {j} {cfg[j]}->{fmt}: E {E2}, Marge {m2:.3f}, ~{mb(b2):.3f} MB {'ok' if ok else ''}  ({time.time() - t0:.0f} s)", flush=True)
                    if ok:
                        kandidaten.append((b2, m2, neu))
                    else:
                        break  # coarser formats of this family will be worse
        if not kandidaten:
            break
        b2, m2, cfg = min(kandidaten, key=lambda k: (k[0], -k[1]))
        bits = b2
        verlauf.append(dict(cfg=list(cfg), E=0, marge=m2, mb=mb(bits)))
        print(f"=> {cfg}: ~{mb(bits):.3f} MB, Marge {m2:.3f}", flush=True)
        json.dump(verlauf, open(a.aus, "w"), indent=1)
    print("Ende", cfg, f"~{mb(bits):.3f} MB", flush=True)
    json.dump(verlauf, open(a.aus, "w"), indent=1)


if __name__ == "__main__":
    main()

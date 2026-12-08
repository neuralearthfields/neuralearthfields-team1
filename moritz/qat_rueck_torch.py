"""Reverse-order progressive quantisation of a memorising sine MLP in PyTorch (same recipe as qat_train.py
chains `qrueck.sh`, for machines without JAX).

Layer j = 1, 2, ..., L-1 is quantised in turn (symmetric b-bit integers, one scale per output column) and
frozen; all later layers (j+1 ... L-1, still float) and all biases are fine-tuned with Adam to repair the new
mistakes. Layer 0 (3 x W, multiplied by w0) stays float32 and fixed. Every `--pruef` steps the exact model
is evaluated on all training points; points with margin < `--marge` fill 1 % of each batch. A stage ends at
E = 0 with every margin >= `--marge_stop`, or after its step budget. The result per stage is saved in the
qat_train.py npz format (j_W, j_b, j_k, j_s) so export_mix.py / export_quant.py can read it.

    python qat_rueck_torch.py --init A.npz --daten data.npz --bits 8,7,7,7,7,7,7,7 --name qr87 --aus out
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def xyz(ll):
    r = ll * (math.pi / 180.0)
    lon, lat = r[:, 0], r[:, 1]
    return torch.stack([torch.cos(lat) * torch.cos(lon), torch.cos(lat) * torch.sin(lon), torch.sin(lat)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--daten", required=True, help="npz with lon, lat (float32), y")
    ap.add_argument("--bits", required=True, help="bits for layers 1..L-1, e.g. 8,7,7,7,7,7,7,7")
    ap.add_argument("--w0", type=float, default=300.0)
    ap.add_argument("--skalen16", action="store_true", help="round the loaded column scales to float16 (for --halb export)")
    ap.add_argument("--skalen", action="store_true", help="train the column scales of all quantised layers in the L-BFGS finish (codes fixed)")
    ap.add_argument("--ste_letzte", action="store_true", help="in the last stage, train the quantised layer itself through fake quantisation")
    ap.add_argument("--polieren", action="store_true", help="first run only the L-BFGS finish on the loaded state (layers >= start float)")
    ap.add_argument("--bis", type=int, default=0, help="last layer to quantise (0 = all); later layers stay float, e.g. 7 keeps the output layer float")
    ap.add_argument("--start", type=int, default=1, help="first layer to quantise (earlier ones must be quantised in --init)")
    ap.add_argument("--lr1", type=float, default=2e-6)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--schritte1", type=int, default=12000)
    ap.add_argument("--schritte", type=int, default=6000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--hart_anteil", type=float, default=0.01)
    ap.add_argument("--marge", type=float, default=0.5)
    ap.add_argument("--marge_stop", type=float, default=0.05)
    ap.add_argument("--pruef", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plateau", type=int, default=1500, help="end the Adam phase when the best E has not improved for this many steps and E < 1000")
    ap.add_argument("--lbfgs", type=int, default=0, help="L-BFGS finishing rounds per stage (0 = off)")
    ap.add_argument("--lbfgs_max", type=int, default=60, help="keep doing L-BFGS rounds while they improve, up to this many")
    ap.add_argument("--lbfgs_geduld", type=int, default=8, help="stop after this many rounds without improvement")
    ap.add_argument("--hinge_kappe", type=float, default=1.0, help="cap of the per-point hinge, so hopeless points do not dominate")
    ap.add_argument("--hinge", type=float, default=0.15, help="target margin of the squared-hinge finishing loss")
    ap.add_argument("--name", required=True)
    ap.add_argument("--aus", default="results_qat")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    aus = Path(a.aus)
    aus.mkdir(parents=True, exist_ok=True)

    d = np.load(a.daten)
    X = torch.from_numpy(np.c_[d["lon"], d["lat"]].astype(np.float32)).to(dev)
    y = torch.from_numpy(d["y"].astype(np.int64)).to(dev)
    N = len(y)
    z = np.load(a.init)
    L = len({k.split("_")[0] for k in z.files})
    W = [torch.tensor(z[f"{j}_W"], dtype=torch.float32, device=dev) for j in range(L)]
    b = [torch.tensor(z[f"{j}_b"], dtype=torch.float32, device=dev) for j in range(L)]
    bits = [32] + [int(t) for t in a.bits.split(",")]
    assert len(bits) == L, (bits, L)
    Wq = [None] * L  # frozen quantised matrices
    S = [None] * L
    K = [None] * L
    for j in range(1, a.start):  # already quantised in --init (saved codes and scales win over recomputation)
        q = 2 ** (bits[j] - 1) - 1
        if f"{j}_k" in z.files and f"{j}_s" in z.files and z[f"{j}_k"].shape == tuple(W[j].shape):
            S[j] = torch.tensor(z[f"{j}_s"], dtype=torch.float32, device=dev).reshape(1, -1)
            if a.skalen16:  # scales as they will be stored (float16), then repaired by the finish
                S[j] = S[j].half().float()
            K[j] = torch.tensor(z[f"{j}_k"], dtype=torch.float32, device=dev)
        else:
            S[j] = W[j].abs().amax(0, keepdim=True) / q
            K[j] = torch.clamp(torch.round(W[j] / S[j]), -q, q)
        Wq[j] = K[j] * S[j]
    print(a.name, "Schichten", [tuple(w.shape) for w in W], "bits", bits, torch.cuda.get_device_name(0), flush=True)

    def vorwaerts(Ws, bs, ll):
        h = torch.sin(a.w0 * (xyz(ll) @ Ws[0] + bs[0]))
        for j in range(1, L - 1):
            h = torch.sin(h @ Ws[j] + bs[j])
        return h @ Ws[L - 1] + bs[L - 1]

    ste = {"j": None}  # layer trained through fake quantisation (straight-through), --ste_letzte

    def fq(i, w):
        q = 2 ** (bits[i] - 1) - 1
        return w + (torch.clamp(torch.round(w / S[i]), -q, q) * S[i] - w).detach()

    def aktuell(Wt, bt):
        return [fq(j, Wt[j]) if j == ste["j"] else (K[j] * S[j] if Wq[j] is not None else Wt[j]) for j in range(L)], bt

    @torch.no_grad()
    def codes_aus(Wt, j):
        q = 2 ** (bits[j] - 1) - 1
        K[j] = torch.clamp(torch.round(Wt[j] / S[j]), -q, q)
        Wq[j] = K[j] * S[j]

    @torch.no_grad()
    def margen(Wt, bt, ch=1 << 19):
        Ws, bs = aktuell(Wt, bt)
        out = []
        for i in range(0, N, ch):
            lg = vorwaerts(Ws, bs, X[i:i + ch])
            yy = y[i:i + ch]
            wahr = lg.gather(1, yy[:, None])[:, 0]
            lg.scatter_(1, yy[:, None], -float("inf"))
            out.append(wahr - lg.max(1).values)
        return torch.cat(out)

    def lade_codes(zb):
        for j in range(1, L):
            if Wq[j] is not None and f"{j}_s" in zb.files:
                S[j] = torch.tensor(zb[f"{j}_s"], dtype=torch.float32, device=dev).reshape(1, -1)
                K[j] = torch.tensor(zb[f"{j}_k"], dtype=torch.float32, device=dev)
                Wq[j] = K[j] * S[j]

    def sichere(Wt, bt, tag, info):
        if ste["j"] is not None:  # codes of the STE layer follow its current weights
            codes_aus(Wt, ste["j"])
        o = {}
        for j in range(L):
            o[f"{j}_W"] = Wt[j].detach().cpu().numpy()
            o[f"{j}_b"] = bt[j].detach().cpu().numpy()
            if Wq[j] is not None:
                o[f"{j}_s"] = S[j].detach().cpu().numpy().astype(np.float32)
                o[f"{j}_k"] = K[j].cpu().numpy().astype(np.int32)
        np.savez(aus / f"{tag}.npz", **o)
        bj = [bits[j] if Wq[j] is not None or j == 0 else 32 for j in range(L)]
        (aus / f"{tag}.json").write_text(json.dumps(dict(vars(a), bits_j=bj, art="sym", w0=a.w0, **info), indent=1))

    def abschluss(Wt, bt, frei, tag):
        """Full-batch L-BFGS on a squared hinge over points with margin < hinge + 0.5.
        Tolerances 0 (the float32 sum over ~1e5 points otherwise ends every step at once); the layer-0 bias is
        left out (it is multiplied by w0, its curvature would wreck the step scaling). If a round changes nothing,
        the optimizer is rebuilt; if that stalls again, a short Adam burst on the hard points shakes it loose."""
        skalen = [j for j in range(1, L) if Wq[j] is not None and j != ste["j"]] if a.skalen else []
        for j in skalen:
            S[j] = S[j].detach().clone().requires_grad_(True)
        params = [Wt[i] for i in frei] + bt[1:] + [S[j] for j in skalen]
        neu = lambda: torch.optim.LBFGS(params, lr=1.0, max_iter=20, history_size=20, line_search_fn="strong_wolfe",
                                        tolerance_grad=0.0, tolerance_change=0.0)
        opt = neu()
        bestes, ohne, vorher, stillstand = None, 0, None, 0
        for r in range(max(a.lbfgs, a.lbfgs_max)):
            if r >= a.lbfgs and ohne >= a.lbfgs_geduld:
                break
            with torch.no_grad():
                m = margen(Wt, bt)
            aktiv = torch.nonzero(m < a.hinge + 0.5)[:, 0]
            E, unter, mm = int((m <= 0).sum()), int((m < a.marge_stop).sum()), round(float(m.min()), 4)
            print({"lbfgs": r, "E": E, "unter_stop": unter, "aktiv": int(len(aktiv)), "marge_min": mm}, flush=True)
            if bestes is None or (E, unter) < bestes:
                bestes, ohne = (E, unter), 0
                sichere(Wt, bt, tag, {"E": E, "lbfgs": r})
            else:
                ohne += 1
            if E == 0 and unter == 0:
                break
            if (E, unter, mm) == vorher:
                stillstand += 1
                if stillstand == 1:
                    opt = neu()
                else:  # Adam burst on 50 % hard points, then a fresh L-BFGS
                    hart = torch.nonzero(m < a.marge)[:, 0]
                    ad = torch.optim.Adam(params, lr=5e-7)
                    for _ in range(300):
                        idx = torch.cat([torch.randint(0, N, (a.batch // 2,), device=dev),
                                         hart[torch.randint(0, len(hart), (a.batch // 2,), device=dev)]])
                        Ws, bs = aktuell(Wt, bt)
                        loss = torch.nn.functional.cross_entropy(vorwaerts(Ws, bs, X[idx]), y[idx])
                        ad.zero_grad(set_to_none=True)
                        loss.backward()
                        ad.step()
                    opt, stillstand = neu(), 0
                    print({"adam_schub": r}, flush=True)
            else:
                stillstand = 0
            vorher = (E, unter, mm)
            Xa, ya = X[aktiv], y[aktiv]

            def closure():  # chunked: same objective, bounded memory for large active sets
                opt.zero_grad(set_to_none=True)
                gesamt = torch.zeros((), device=dev)
                for i in range(0, len(Xa), 1 << 18):
                    Ws, bs = aktuell(Wt, bt)
                    lg = vorwaerts(Ws, bs, Xa[i:i + (1 << 18)])
                    yy = ya[i:i + (1 << 18)]
                    wahr = lg.gather(1, yy[:, None])[:, 0]
                    andere = lg.scatter(1, yy[:, None], -1e9).max(1).values
                    loss = torch.relu(a.hinge - (wahr - andere)).pow(2).sum()
                    loss.backward()
                    gesamt = gesamt + loss.detach()
                return gesamt
            opt.step(closure)
        for j in skalen:
            S[j] = S[j].detach()
        return bestes

    if a.polieren:  # finisher only, on the loaded state: layers start..L-1 float and trainable
        frei = list(range(a.start, L))
        Wt = [w.clone().requires_grad_(i in frei) for i, w in enumerate(W)]
        bt = [v.clone().requires_grad_(True) for v in b]
        r = abschluss(Wt, bt, frei, f"{a.name}_P")
        print(f"{a.name}_P E {r[0]}", flush=True)
        zb = np.load(aus / f"{a.name}_P.npz")
        W = [torch.tensor(zb[f"{i}_W"], dtype=torch.float32, device=dev) for i in range(L)]
        b = [torch.tensor(zb[f"{i}_b"], dtype=torch.float32, device=dev) for i in range(L)]
        lade_codes(zb)

    letzte = a.bis or (L - 1)
    for j in range(a.start, letzte + 1):
        q = 2 ** (bits[j] - 1) - 1
        S[j] = W[j].abs().amax(0, keepdim=True) / q
        K[j] = torch.clamp(torch.round(W[j] / S[j]), -q, q)
        Wq[j] = K[j] * S[j]
        frei = list(range(j + 1, L))
        ste["j"] = j if (a.ste_letzte and j == letzte) else None
        frei_adam = ([j] if ste["j"] is not None else []) + frei
        Wt = [w.clone().requires_grad_(i in frei_adam) for i, w in enumerate(W)]
        bt = [v.clone().requires_grad_(True) for v in b]
        params = [Wt[i] for i in frei_adam] + bt
        m = margen(Wt, bt)
        E = int((m <= 0).sum())
        schwer = E > 1000  # many new mistakes: larger lr and more steps
        lr0, schritte = (a.lr1, a.schritte1) if schwer else (a.lr, a.schritte)
        opt = torch.optim.Adam(params, lr=lr0)
        sched = lambda s: min(1.0, (s + 1) / a.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, schritte) / schritte)))
        tag = f"{a.name}_L{j}"
        print({"stufe": j, "schritt": 0, "E": E, "marge_min": float(m.min()), "frei": frei, "lr": lr0, "schritte": schritte}, flush=True)
        bestes = (E, int((m < a.marge_stop).sum()))
        sichere(Wt, bt, tag, {"E": E})
        hart = torch.nonzero(m < a.marge)[:, 0]
        nh = int(a.batch * a.hart_anteil)
        letzte_besserung = 0
        t0 = time.time()
        for s in range(schritte):
            if bestes[0] == 0 and bestes[1] == 0:
                break
            for g in opt.param_groups:
                g["lr"] = lr0 * sched(s)
            idx = torch.randint(0, N, (a.batch - nh,), device=dev)
            if len(hart):
                idx = torch.cat([idx, hart[torch.randint(0, len(hart), (nh,), device=dev)]])
            Ws, bs = aktuell(Wt, bt)
            loss = torch.nn.functional.cross_entropy(vorwaerts(Ws, bs, X[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (s + 1) % a.pruef == 0 or s + 1 == schritte:
                m = margen(Wt, bt)
                E = int((m <= 0).sum())
                unter = int((m < a.marge_stop).sum())
                print({"stufe": j, "schritt": s + 1, "E": E, "marge_min": round(float(m.min()), 4), "unter_stop": unter,
                       "zeit": round(time.time() - t0)}, flush=True)
                hart = torch.nonzero(m < a.marge)[:, 0]
                if (E, unter) < bestes:
                    bestes = (E, unter)
                    letzte_besserung = s
                    sichere(Wt, bt, tag, {"E": E, "schritt": s + 1})
                elif bestes[0] < 1000 and s - letzte_besserung >= a.plateau:
                    print({"plateau": s + 1, "bestes": bestes}, flush=True)
                    break
        if a.lbfgs and bestes != (0, 0):
            zb = np.load(aus / f"{tag}.npz")  # start the finish from the best Adam state
            with torch.no_grad():
                for i in range(L):
                    Wt[i].copy_(torch.from_numpy(zb[f"{i}_W"]))
                    bt[i].copy_(torch.from_numpy(zb[f"{i}_b"]))
            if ste["j"] is not None:  # freeze the STE layer at its current codes; L-BFGS sees only smooth parameters
                codes_aus(Wt, ste["j"])
                ste["j"] = None
            r = abschluss(Wt, bt, frei, tag + "_lb")
            if r is not None and r < bestes:
                bestes = r
                import shutil
                shutil.copy(aus / f"{tag}_lb.npz", aus / f"{tag}.npz")
                shutil.copy(aus / f"{tag}_lb.json", aus / f"{tag}.json")
        print(f"{tag} E {bestes[0]}", flush=True)
        # continue from the best state of this stage
        zb = np.load(aus / f"{tag}.npz")
        W = [torch.tensor(zb[f"{i}_W"], dtype=torch.float32, device=dev) for i in range(L)]
        b = [torch.tensor(zb[f"{i}_b"], dtype=torch.float32, device=dev) for i in range(L)]
        lade_codes(zb)


if __name__ == "__main__":
    main()

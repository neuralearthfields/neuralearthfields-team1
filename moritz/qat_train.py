"""Quantisation-aware fine-tuning (QAT) of a memorising sine MLP for the Most Efficient Overfitter.

The score is S = file size in MB + E², so the goal is E = 0 with as few bits per weight as possible.
All weight matrices except the first (3 x W, scaled by w0, tiny and very sensitive) are fake-quantised to
`--bits` bits per value with a learned scale per output column (LSQ-style straight-through estimator).
Every `--pruef` steps the exact quantised model is evaluated on all 5,504,940 training points; points that
are wrong or whose logit margin is below `--marge` form a hard set that fills part of every later batch.
The run stops once E = 0 and every margin is at least `--marge_stop` (headroom for float differences
between JAX on GPU and onnxruntime on CPU).

Start from a trained float checkpoint (`--init ckpt.npz`) or from scratch (`--init none`, then the
network trains in float for `--quant_ab` steps before quantisation is switched on).

    python qat_train.py --init results/of_sin_2250k.npz --bits 4 --w0 300 --schritte 30000 --name q4
Export with export_quant.py.
"""
import argparse
import json
import math
import time
from functools import partial
from pathlib import Path

import nef_train as nt  # sets the matmul precision to "highest" on import
import jax
import jax.numpy as jnp
import numpy as np
import optax

NKL = nt.NKL


def stufen(bits, art):
    """Integer range of the codes: 'sym' = -q..q (zero exact), 'mitte' = -2^(b-1)..2^(b-1)-1 shifted by 0.5."""
    if art == "sym":
        q = 2 ** (bits - 1) - 1
        return -q, q, 0.0
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1, 0.5


def runde_ste(x):
    return x + jax.lax.stop_gradient(jnp.round(x) - x)


def boden_ste(x):
    return x + jax.lax.stop_gradient(jnp.floor(x) - x)


def fake_quant(W, s, bits, art):
    lo, hi, off = stufen(bits, art)
    if off == 0.0:
        k = jnp.clip(runde_ste(W / s), lo, hi)
    else:
        k = jnp.clip(boden_ste(W / s), lo, hi)
    return (k + off) * s


def mantisse_ste(W, m):
    """Round to m mantissa bits (same formula as quant_probe.mantisse), straight-through gradient."""
    e = jnp.floor(jnp.log2(jnp.maximum(jnp.abs(W), 1e-30)))
    st = jax.lax.stop_gradient(2.0 ** (e - m))
    return W + jax.lax.stop_gradient(jnp.round(W / st) * st - W)


def codes(W, s, bits, art):
    lo, hi, off = stufen(bits, art)
    k = jnp.round(W / s) if off == 0.0 else jnp.floor(W / s)
    return jnp.clip(k, lo, hi).astype(jnp.int32)


def start_skala(W, bits, art, clip):
    lo, hi, off = stufen(bits, art)
    return jnp.max(jnp.abs(W), axis=0, keepdims=True) * clip / (hi + off)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="checkpoint .npz from nef_train.py, or 'none'")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--bits_letzte", type=int, default=0, help="bits of the output layer (0 = --bits)")
    ap.add_argument("--art", default="", choices=["", "sym", "mitte"], help="default: sym for >= 4 bits, else mitte")
    ap.add_argument("--bits_liste", default="", help="bits per layer, e.g. 32,32,32,32,8,8,8,8,8 (32 = float)")
    ap.add_argument("--trainierbar", default="", help="layers whose W is trained, e.g. 0,1,2,3 (biases always); empty = all")
    ap.add_argument("--clip", type=float, default=1.0, help="initial scale = clip * max|w| per column")
    ap.add_argument("--w0", type=float, default=300.0)
    ap.add_argument("--tiefe", type=int, default=8, help="only for --init none")
    ap.add_argument("--budget", type=int, default=2250000, help="only for --init none")
    ap.add_argument("--quant_ab", type=int, default=0, help="float steps before quantisation (for --init none)")
    ap.add_argument("--opt", default="adam", choices=["adam", "soap"])
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_ende", type=float, default=0.03, help="final lr as a fraction of --lr (cosine)")
    ap.add_argument("--lr_skala", type=float, default=0.1, help="lr factor for the scales")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--plan", default="cos", choices=["cos", "exp"], help="exp = like nef_train (x decay_rate per 1000 steps)")
    ap.add_argument("--decay_rate", type=float, default=0.93)
    ap.add_argument("--schritte", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--hart_anteil", type=float, default=0.25, help="share of each batch drawn from the hard set")
    ap.add_argument("--marge", type=float, default=1.0, help="hard set = margin below this")
    ap.add_argument("--marge_stop", type=float, default=0.05)
    ap.add_argument("--pruef", type=int, default=1000, help="steps between full evaluations")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--daten", default="data")
    ap.add_argument("--aus", default="results_qat")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    art = a.art or ("sym" if a.bits >= 4 else "mitte")
    bl = a.bits_letzte or a.bits
    name = a.name or f"qat_b{a.bits}_{art}"
    aus = Path(a.aus)
    aus.mkdir(parents=True, exist_ok=True)

    Xtr, ytr, *_ = nt.lade(a.daten)
    N = len(ytr)
    X = jnp.asarray(Xtr, jnp.float32)
    y = jnp.asarray(ytr)

    if a.init == "none":
        w = nt.breite_fuer(a.tiefe, a.budget, False)
        p0 = nt.init_params(jax.random.PRNGKey(a.seed), "sin", a.tiefe, w, a.w0)
    else:
        z = np.load(a.init)
        n = len({k.split("_")[0] for k in z.files})
        p0 = [{"W": jnp.asarray(z[f"{i}_W"], jnp.float32), "b": jnp.asarray(z[f"{i}_b"], jnp.float32)} for i in range(n)]
    L = len(p0)
    bits_j = [int(b) for b in a.bits_liste.split(",")] if a.bits_liste else [32] + [a.bits] * (L - 2) + [bl]
    assert len(bits_j) == L and bits_j[0] == 32, bits_j
    frei = set(range(L)) if not a.trainierbar else {int(t) for t in a.trainierbar.split(",")}
    params = []
    for j, l in enumerate(p0):
        d = dict(l)
        if j > 0 and 0 < bits_j[j] < 32:
            d["s"] = start_skala(l["W"], bits_j[j], art, a.clip)
        params.append(d)
    P = sum(int(l["W"].size + l["b"].size) for l in p0)
    bytes_gewichte = sum(int(p0[j]["W"].size) * (bits_j[j] if bits_j[j] > 0 else 5 - bits_j[j]) / 8 for j in range(L))
    print(name, "Schichten", [tuple(l["W"].shape) for l in p0], "P", P, "bits", bits_j, art,
          f"Gewichte ~{bytes_gewichte / 1e6:.3f} MB", jax.devices(), flush=True)

    fwd = nt.make_forward("sin", a.w0, 5.0)

    def quant_params(p, an=True):
        out = []
        for j, l in enumerate(p):
            if j == 0 or not an or bits_j[j] >= 32:
                out.append({"W": l["W"], "b": l["b"]})
            elif bits_j[j] < 0:  # float with -bits mantissa bits (codebook export)
                out.append({"W": mantisse_ste(l["W"], -bits_j[j]), "b": l["b"]})
            else:
                out.append({"W": fake_quant(l["W"], jnp.abs(l["s"]) + 1e-12, bits_j[j], art), "b": l["b"]})
        return out

    def verlust(p, Xb, yb, an):
        lg = fwd(quant_params(p, an), Xb)
        return optax.softmax_cross_entropy_with_integer_labels(lg, yb).mean()

    if a.plan == "exp":
        sched = optax.join_schedules([optax.linear_schedule(0.0, a.lr, a.warmup),
                                      optax.exponential_decay(a.lr, 1000, a.decay_rate)], [a.warmup])
    else:
        sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, a.warmup, a.schritte, a.lr * a.lr_ende)
    if a.opt == "adam":
        basis = optax.adam(sched)
    else:
        basis = nt.soap(learning_rate=sched, b1=0.95, b2=0.95, eps=1e-8, precondition_frequency=10)
    maske_s = jax.tree_util.tree_map_with_path(lambda pfad, _: pfad[-1].key == "s", params)
    maske_fest = jax.tree_util.tree_map_with_path(
        lambda pfad, _: pfad[-1].key in ("W", "s") and pfad[0].idx not in frei, params)
    tx = optax.chain(basis, optax.masked(optax.scale(a.lr_skala), maske_s), optax.masked(optax.scale(0.0), maske_fest))
    st = tx.init(params)

    nh = int(a.batch * a.hart_anteil)
    nz = a.batch - nh

    def schritte_fn(an):
        @jax.jit
        def f(p, s, key, hart):
            def body(i, c):
                p, s, k = c
                k, k1, k2 = jax.random.split(k, 3)
                if an:
                    idx = jnp.concatenate([jax.random.randint(k1, (nz,), 0, N),
                                           hart[jax.random.randint(k2, (nh,), 0, hart.shape[0])]])
                else:
                    idx = jax.random.randint(k1, (a.batch,), 0, N)
                g = jax.grad(verlust)(p, X[idx], y[idx], an)
                u, s = tx.update(g, s, p)
                return optax.apply_updates(p, u), s, k
            return jax.lax.fori_loop(0, 100, body, (p, s, key))
        return f

    schritte_an, schritte_aus = schritte_fn(True), schritte_fn(False)

    @partial(jax.jit, static_argnums=3)
    def margen_chunk(p, Xc, yc, an=True):
        lg = fwd(quant_params(p, an), Xc)
        wahr = jnp.take_along_axis(lg, yc[:, None], 1)[:, 0]
        andere = jnp.where(jax.nn.one_hot(yc, NKL, dtype=bool), -jnp.inf, lg).max(1)
        return wahr - andere

    def margen(p, an=True, chunk=1 << 19):
        return np.concatenate([np.asarray(margen_chunk(p, X[i:i + chunk], y[i:i + chunk], an)) for i in range(0, N, chunk)])

    def hartmenge(m):
        h = np.nonzero(m < a.marge)[0]
        if len(h) == 0:
            h = np.argsort(m)[:1024]
        return jnp.asarray(np.resize(h, 1 << 20).astype(np.int32))

    def sichere(p, tag, info):
        out = {}
        for j, l in enumerate(p):
            out[f"{j}_W"] = np.asarray(l["W"])
            out[f"{j}_b"] = np.asarray(l["b"])
            if j > 0 and 0 < bits_j[j] < 32:
                s = np.abs(np.asarray(l["s"])) + 1e-12
                out[f"{j}_s"] = s.astype(np.float32)
                out[f"{j}_k"] = np.asarray(codes(l["W"], jnp.asarray(s), bits_j[j], art))
        np.savez(aus / f"{name}{tag}.npz", **out)
        (aus / f"{name}{tag}.json").write_text(json.dumps(dict(vars(a), art=art, bits_j=bits_j, P=P, **info), indent=1))

    key = jax.random.PRNGKey(a.seed + 1)
    t0 = time.time()
    m = margen(params) if a.quant_ab == 0 else np.zeros(N) - 1
    E = int((m <= 0).sum())
    print({"schritt": 0, "E": E, "marge_min": float(m.min()), "hart": int((m < a.marge).sum())}, flush=True)
    hart = hartmenge(m)
    bestes = (E, -1)
    verlauf = []
    for s in range(0, a.schritte, 100):
        an = s >= a.quant_ab
        if an and s == a.quant_ab and a.quant_ab > 0:  # scales from the trained float weights
            for j in range(1, L):
                if 0 < bits_j[j] < 32:
                    params[j]["s"] = start_skala(params[j]["W"], bits_j[j], art, a.clip)
            m = margen(params)
            hart = hartmenge(m)
            print({"quant_an": s, "E": int((m <= 0).sum()), "marge_min": float(m.min())}, flush=True)
        params, st, key = (schritte_an if an else schritte_aus)(params, st, key, hart)
        if (s + 100) % a.pruef == 0 or s + 100 >= a.schritte:
            m = margen(params, an)
            E = int((m <= 0).sum())
            info = {"schritt": s + 100, "E": E, "marge_min": float(m.min()), "hart": int((m < a.marge).sum()),
                    "unter_stop": int((m < a.marge_stop).sum()), "quant": an, "zeit": round(time.time() - t0)}
            verlauf.append(info)
            print(info, flush=True)
            if an:
                hart = hartmenge(m)
                if E < bestes[0] or (E == 0 and info["unter_stop"] <= bestes[1]):
                    bestes = (E, info["unter_stop"])
                    sichere(params, "", dict(info, verlauf=verlauf))
                if E == 0 and info["unter_stop"] == 0:
                    print("fertig: E = 0 und alle Margen >=", a.marge_stop, flush=True)
                    break
            if not math.isfinite(float(m.min())):
                break
    sichere(params, "_letzt", dict(verlauf[-1] if verlauf else {}, verlauf=verlauf))
    print("bestes", bestes, "Zeit", round(time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

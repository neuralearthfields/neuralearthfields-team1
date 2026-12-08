"""Neural Earth Fields: kleine MLPs (≤10k Parameter) für (lon, lat) → WorldCover-Klasse.

Optimierer nach PINNpipe (github.com/KevinvonBargen/PINNpipe):
  adam            Adam, Minibatch
  soap            SOAP, Minibatch (PINNpipe: lr 3e-3, b1=b2=0.95, Warmup 2000, ×0.9 je 1000 Schritte)
  soap_ssbroyden2 SOAP, danach SSBroyden2 im Vollbatch (float64, Wolfe-Liniensuche, dichte inverse Hesse-Näherung)

Eingang: lon/lat in Grad → Einheitsvektor xyz (keine Parameter), oder mit --eingang sh --L L reelle
Kugelflächenfunktionen bis Grad L−1 (L² Merkmale) wie Rußwurm et al. 2024 (kugelfl.py). Ausgang: 11 Logits.
Aufruf: nef_train.py --act sin --tiefe 4 --budget 10000 --opt soap ...  (s. argparse unten)
"""
import argparse, json, math, os, time
from pathlib import Path

import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# wie PINNpipe: SOAP→SSBroyden durchgehend in float64, sonst float32
F64 = ("soap_ssbroyden2" in sys.argv and "--f32" not in sys.argv) or "--f64" in sys.argv
import jax

jax.config.update("jax_enable_x64", F64)
if "--tf32" not in sys.argv:  # A40: sonst TF32-Matmul (~1e-3 rel. ≈ 6 km auf der Kugel)
    jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
import numpy as np
import optax
from jax.flatten_util import ravel_pytree

from pinnpipe_opt.soap import soap
from pinnpipe_opt.broyden import broyden
from kugelfl import sh_merkmale

NKL = 11
DT = jnp.float64 if F64 else jnp.float32
GATED = {"glu": jax.nn.sigmoid, "reglu": jax.nn.relu, "geglu": jax.nn.gelu, "swiglu": jax.nn.silu}
PERIODISCH = {"sin", "finer", "gauss"}  # erste Schicht mit Frequenzfaktor w0 (SIREN-Art)


def act_fn(name, a):
    if name == "relu": return jax.nn.relu
    if name in ("silu", "swish"): return jax.nn.silu
    if name == "gelu": return jax.nn.gelu
    if name == "tanh": return jnp.tanh
    if name == "mish": return lambda x: x * jnp.tanh(jax.nn.softplus(x))
    if name == "sin": return jnp.sin
    if name == "finer": return lambda x: jnp.sin((jnp.abs(x) + 1.0) * x)  # FINER (Liu et al. 2024)
    if name == "gauss": return lambda x: jnp.exp(-0.5 * x * x)  # Ramasinghe & Lucey 2022
    if name == "snake": return lambda x: x + jnp.sin(a * x) ** 2 / a  # Ziyin et al. 2020
    raise ValueError(name)


def n_params(tiefe, w, gated, d_in=3):
    m = 2 if gated else 1
    return (d_in * m * w + m * w) + (tiefe - 1) * (w * m * w + m * w) + (w * NKL + NKL)


def breite_fuer(tiefe, budget, gated, d_in=3):
    w = 1
    while n_params(tiefe, w + 1, gated, d_in) <= budget:
        w += 1
    return w


def init_params(key, act, tiefe, w, w0, d_in=3):
    gated = act in GATED
    m = 2 if gated else 1
    dims = [d_in] + [w] * tiefe
    params = []
    for i in range(tiefe):
        key, k = jax.random.split(key)
        fin, fout = dims[i], dims[i + 1] * m
        if act in PERIODISCH:
            lim = 1.0 / fin if i == 0 else math.sqrt(6.0 / fin)
            if act == "gauss" and i > 0:
                lim = math.sqrt(6.0 / (fin + fout))
            W = jax.random.uniform(k, (fin, fout), minval=-lim, maxval=lim)
        elif act in ("tanh", "snake"):
            W = jax.random.uniform(k, (fin, fout), minval=-1, maxval=1) * math.sqrt(6.0 / (fin + fout))
        else:
            W = jax.random.normal(k, (fin, fout)) * math.sqrt(2.0 / fin)
        params.append({"W": W.astype(DT), "b": jnp.zeros(fout, DT)})
    key, k = jax.random.split(key)
    params.append({"W": (jax.random.normal(k, (w, NKL)) * math.sqrt(1.0 / w)).astype(DT),
                   "b": jnp.zeros(NKL, DT)})
    return params


def lonlat_xyz(ll):
    r = jnp.deg2rad(ll)
    lon, lat = r[:, 0], r[:, 1]
    return jnp.stack([jnp.cos(lat) * jnp.cos(lon), jnp.cos(lat) * jnp.sin(lon), jnp.sin(lat)], 1)


def eingang_fn(eingang, L):
    if eingang == "sh":
        return lambda ll: sh_merkmale(ll[:, 0], ll[:, 1], L, jnp)
    return lonlat_xyz


def make_forward(act, w0, snake_a, eingang="xyz", L=0):
    gated = act in GATED
    f = GATED[act] if gated else act_fn(act, snake_a)
    kodiere = eingang_fn(eingang, L)

    def forward(params, ll):
        h = kodiere(ll)
        for i, lyr in enumerate(params[:-1]):
            z = h @ lyr["W"] + lyr["b"]
            if i == 0 and act in PERIODISCH:
                z = w0 * z
            if gated:
                u, v = jnp.split(z, 2, axis=-1)
                h = f(u) * v
            else:
                h = f(z)
        return h @ params[-1]["W"] + params[-1]["b"]

    return forward


def lade(daten, testdatei="test_notebook.npz"):
    tr = np.load(f"{daten}/train_5km.npz")
    te = np.load(f"{daten}/{testdatei}")
    return (np.c_[tr["lon"], tr["lat"]], tr["y"].astype(np.int32),
            np.c_[te["lon"], te["lat"]], te["y"].astype(np.int32), te["dist_km"], te["nn_y"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--act", default="sin")
    ap.add_argument("--tiefe", type=int, default=4)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--breite", type=int, default=0, help="statt Budget")
    ap.add_argument("--opt", default="soap", choices=["adam", "soap", "soap_ssbroyden2"])
    ap.add_argument("--schritte", type=int, default=20000, help="Schritte erster Ordnung")
    ap.add_argument("--batch", type=int, default=65536)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--decay_steps", type=int, default=1000)
    ap.add_argument("--decay_rate", type=float, default=0.9)
    ap.add_argument("--w0", type=float, default=0.0, help="Frequenzfaktor 1. Schicht (0 = Standard je Aktivierung)")
    ap.add_argument("--snake_a", type=float, default=5.0)
    ap.add_argument("--bfgs_iter", type=int, default=2000)
    ap.add_argument("--bfgs_minuten", type=float, default=60.0)
    ap.add_argument("--bfgs_chunk", type=int, default=1 << 19)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--f64", action="store_true", help="auch Adam/SOAP in float64")
    ap.add_argument("--tf32", action="store_true", help="TF32-Matmul erlauben (alter Stand, schneller, ungenauer)")
    ap.add_argument("--f32", action="store_true", help="SOAP→SSBroyden2 in float32 (schneller auf A40)")
    ap.add_argument("--daten", default="data", help="Ordner mit train_5km.npz und der Testdatei (prepare_data.py)")
    ap.add_argument("--testdatei", default="test_notebook.npz")
    ap.add_argument("--aus", default="results")
    ap.add_argument("--verlust", default="ce", choices=["ce", "kappung"])
    ap.add_argument("--tau", type=float, default=1.0, help="Sättigung für --verlust kappung")
    ap.add_argument("--eingang", default="xyz", choices=["xyz", "sh"],
                    help="xyz = Einheitsvektor; sh = Kugelflächenfunktionen (Rußwurm et al. 2024)")
    ap.add_argument("--L", type=int, default=10, help="Anzahl Legendre-Grade für --eingang sh (L² Merkmale)")
    ap.add_argument("--weich", type=int, default=0,
                    help="weiche Ziele: Klassenverteilung der K nächsten Trainingspunkte (inkl. Punkt selbst), 0 = aus")
    ap.add_argument("--alpha", type=float, default=1.0, help="Anteil der Nachbarverteilung am Ziel (Rest: eigenes Label)")
    ap.add_argument("--init", default="", help="Startgewichte aus einer .npz (Schlüssel <i>_W, <i>_b), z. B. nach Pruning")
    ap.add_argument("--rauschen_ab", type=int, default=-1,
                    help="from this step on, add uniform weight noise of one b-bit quantisation step (hidden layers 1..L-1); -1 = off")
    ap.add_argument("--rauschen_bis", type=int, default=10**9, help="last step with weight noise (then clean steps)")
    ap.add_argument("--rauschen_bits", type=int, default=6)
    ap.add_argument("--name", default="")
    a = ap.parse_args()

    gated = a.act in GATED
    d_in = a.L * a.L if a.eingang == "sh" else 3
    w = a.breite or breite_fuer(a.tiefe, a.budget, gated, d_in)
    w0 = a.w0 or (30.0 if a.act in PERIODISCH else 1.0)
    P = n_params(a.tiefe, w, gated, d_in)
    ein = f"_sh{a.L}" if a.eingang == "sh" else ""
    name = a.name or f"{a.opt}_{a.act}{ein}_d{a.tiefe}_w{w}_s{a.seed}"
    aus = Path(a.aus); aus.mkdir(parents=True, exist_ok=True)
    if (aus / f"{name}.json").exists():
        print("schon da", name); return
    print(name, "Parameter", P, "Eingang", a.eingang, "d_in", d_in, "w0", w0, jax.devices(), flush=True)

    Xtr, ytr, Xte, yte, dte, nnte = lade(a.daten, a.testdatei)
    N = len(ytr)
    Xtr32, ytr_d = jnp.asarray(Xtr, DT), jnp.asarray(ytr)
    ziel_d = ytr_d
    if a.weich > 0:  # Nachbarschafts-Verteilung als weiches Ziel
        from scipy.spatial import cKDTree
        lo, la = np.deg2rad(Xtr[:, 0]), np.deg2rad(Xtr[:, 1])
        v = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        _, nb = cKDTree(v).query(v, k=a.weich, workers=-1)
        Q = np.zeros((N, NKL), np.float32)
        for j in range(a.weich):
            Q[np.arange(N), ytr[nb[:, j]]] += 1.0 / a.weich
        Q = a.alpha * Q + (1 - a.alpha) * np.eye(NKL, dtype=np.float32)[ytr]
        ziel_d = jnp.asarray(Q, DT)
        print("weiche Ziele: K", a.weich, "alpha", a.alpha, "Anteil Punkte mit eigenem Label < 1:", float((Q[np.arange(N), ytr] < 1).mean()), flush=True)
    fwd = make_forward(a.act, w0, a.snake_a, a.eingang, a.L)
    params = init_params(jax.random.PRNGKey(a.seed), a.act, a.tiefe, w, w0, d_in)
    if a.init:
        z0 = np.load(a.init)
        neu = [{"W": jnp.asarray(z0[f"{i}_W"], DT), "b": jnp.asarray(z0[f"{i}_b"], DT)} for i in range(len(params))]
        assert all(n["W"].shape == o["W"].shape and n["b"].shape == o["b"].shape for n, o in zip(neu, params)), "Formen passen nicht"
        params = neu
        print("Startgewichte aus", a.init, flush=True)
    assert sum(p.size for p in jax.tree_util.tree_leaves(params)) == P

    def ce(params, X, y):
        if y.ndim == 2:  # weiche Ziele
            l = optax.softmax_cross_entropy(fwd(params, X), y)
        else:
            l = optax.softmax_cross_entropy_with_integer_labels(fwd(params, X), y)
        if a.verlust == "kappung":  # sättigt bei tau: hoffnungslose Punkte ziehen kaum noch Kapazität
            l = a.tau * (1.0 - jnp.exp(-l / a.tau))
        return l.mean()

    @jax.jit
    def vorhersage(params, X):
        return jnp.argmax(fwd(params, X), -1)

    def fehler(params, X, y, chunk=1 << 20):
        e = 0
        for i in range(0, len(y), chunk):
            e += int((vorhersage(params, X[i:i + chunk]) != y[i:i + chunk]).sum())
        return e

    verlauf = []
    t0 = time.time()

    # ---------- Phase 1: erste Ordnung ----------
    lr = optax.exponential_decay(a.lr, a.decay_steps, a.decay_rate)
    if a.warmup > 0:
        lr = optax.join_schedules([optax.linear_schedule(0.0, a.lr, a.warmup), lr], [a.warmup])
    if a.opt == "adam":
        tx = optax.adam(lr)
    else:
        tx = soap(learning_rate=lr, b1=0.95, b2=0.95, eps=1e-8, precondition_frequency=10)
    opt_state = tx.init(params)

    qmax = 2 ** (a.rauschen_bits - 1) - 1

    def verrauscht(p, k):
        """Hidden layers get W + U(-s/2, s/2), s = one quantisation step per output column (straight-through)."""
        out = [p[0]]
        for j in range(1, len(p)):
            k, kk = jax.random.split(k)
            st = jax.lax.stop_gradient(jnp.max(jnp.abs(p[j]["W"]), axis=0, keepdims=True) / qmax)
            r = jax.random.uniform(kk, p[j]["W"].shape, p[j]["W"].dtype, -0.5, 0.5) * st
            out.append({"W": p[j]["W"] + r, "b": p[j]["b"]})
        return out

    def mache_schritte(rauschen):
        @jax.jit
        def schritte(params, opt_state, key):
            def body(i, c):
                p, s, k = c
                k, kk, kr = jax.random.split(k, 3)
                idx = jax.random.randint(kk, (a.batch,), 0, N)
                if rauschen:
                    l, g = jax.value_and_grad(lambda q: ce(verrauscht(q, kr), Xtr32[idx], ziel_d[idx]))(p)
                else:
                    l, g = jax.value_and_grad(ce)(p, Xtr32[idx], ziel_d[idx])
                u, s = tx.update(g, s, p)
                return optax.apply_updates(p, u), s, k
            return jax.lax.fori_loop(0, 100, body, (params, opt_state, key))
        return schritte

    schritte_rein, schritte_rausch = mache_schritte(False), mache_schritte(True)

    key = jax.random.PRNGKey(a.seed + 1)
    Xmon, ymon = Xtr32[::11], ytr_d[::11]  # ~500k Punkte zur Überwachung
    for s in range(0, a.schritte, 100):
        mit_rauschen = 0 <= a.rauschen_ab <= s < a.rauschen_bis
        params, opt_state, key = (schritte_rausch if mit_rauschen else schritte_rein)(params, opt_state, key)
        if (s + 100) % 1000 == 0 or s + 100 >= a.schritte:
            l = float(ce(params, Xmon, ymon))
            acc = float((vorhersage(params, Xmon) == ymon).mean())
            verlauf.append({"phase": 1, "schritt": s + 100, "loss": l, "acc_mon": acc, "zeit": time.time() - t0})
            if (s + 100) % 5000 == 0:
                print(verlauf[-1], flush=True)
            if not math.isfinite(l):
                break
    t1 = time.time()

    # ---------- Phase 2: SSBroyden2 (Vollbatch) ----------
    bfgs_info = {}
    if a.opt == "soap_ssbroyden2":
        dt = DT
        C = a.bfgs_chunk
        npad = (-N) % C
        Xf = jnp.asarray(np.concatenate([Xtr, np.zeros((npad, 2))]), dt).reshape(-1, C, 2)
        yf = jnp.asarray(np.concatenate([ytr, np.zeros(npad, np.int32)])).reshape(-1, C)
        mf = jnp.asarray(np.concatenate([np.ones(N), np.zeros(npad)]), dt).reshape(-1, C)
        p64 = jax.tree_util.tree_map(lambda x: x.astype(dt), params)

        @jax.checkpoint
        def chunk_loss(p, xyz):
            X, y, m = xyz
            l = optax.softmax_cross_entropy_with_integer_labels(fwd(p, X), y)
            return (l * m).sum()

        def voll_loss(p):
            return jax.lax.map(lambda c: chunk_loss(p, c), (Xf, yf, mf)).sum() / N

        opt = broyden(name="SSBroyden2", c1=1e-4, c2=0.9, alpha0=1.0, tau=0.5, eps=1e-12)
        bstate = opt.init(p64)
        vg = jax.jit(jax.value_and_grad(voll_loss))

        @jax.jit
        def bupdate(p, st, l, g):
            u, st = opt.update(g, st, p, value=l, grad=g, value_fn=voll_loss)
            return optax.apply_updates(p, u), st

        it = 0
        tb = time.time()
        l, g = vg(p64)
        while it < a.bfgs_iter and (time.time() - tb) / 60 < a.bfgs_minuten:
            pn, sn = bupdate(p64, bstate, l, g)
            ln, gn = vg(pn)  # Verlust+Gradient am neuen Punkt, zugleich NaN-Prüfung wie PINNpipe
            if not math.isfinite(float(ln)):
                print("NaN in SSBroyden, Abbruch bei", it); break
            p64, bstate, l, g = pn, sn, ln, gn
            it += 1
            if it % 25 == 0:
                acc = float((vorhersage(p64, Xmon.astype(dt)) == ymon).mean())
                verlauf.append({"phase": 2, "schritt": a.schritte + it, "loss": float(l), "acc_mon": acc,
                                "zeit": time.time() - t0})
                if it % 100 == 0:
                    print(verlauf[-1], flush=True)
        bfgs_info = {"bfgs_iter": it, "bfgs_s_je_iter": (time.time() - tb) / max(it, 1), "dtype": str(jnp.dtype(DT))}
        params = p64
    t2 = time.time()

    # ---------- Auswertung ----------
    dt_eval = jax.tree_util.tree_leaves(params)[0].dtype
    E = fehler(params, jnp.asarray(Xtr, dt_eval), ytr_d)
    pte = np.asarray(vorhersage(params, jnp.asarray(Xte, dt_eval)))
    ok = pte == yte
    bins = [0, 1, 2, 3, 4, 100]
    nach_abstand = {f"{bins[i]}-{bins[i+1]}km": float(ok[(dte >= bins[i]) & (dte < bins[i + 1])].mean())
                    for i in range(len(bins) - 1)}
    res = dict(vars(a), name=name, breite=w, d_in=d_in, w0_eff=w0, P=P, E=E, score=P + E * E, acc_train=1 - E / N,
               acc_1km=float(ok.mean()), acc_1km_nn=float((nnte == yte).mean()), acc_1km_nach_abstand=nach_abstand,
               zeit_phase1_s=t1 - t0, zeit_phase2_s=t2 - t1, verlauf=verlauf, **bfgs_info)
    print({k: res[k] for k in ("name", "P", "E", "acc_train", "acc_1km", "acc_1km_nn", "zeit_phase1_s", "zeit_phase2_s")},
          flush=True)
    np.savez(aus / f"{name}.npz", **{f"{i}_{k}": np.asarray(v) for i, l in enumerate(params) for k, v in l.items()})
    (aus / f"{name}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

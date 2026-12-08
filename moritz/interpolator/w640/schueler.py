"""Welt-Schüler auf flächendeckenden 640-m-Zielen (nur MLPs):
logits = BETA * max(log_softmax(Basisnetz ReLU 3M), -KAPPE) + Sinus-MLP-Korrektur.
Ziel je Zelle = Lehrer(640-m-AEF) x Basis (Produkt, normiert); Eingang = zufälliger Ort in der Zelle (Jitter +-320 m).
Dazu echte 5-km-Labels (anteil_echt). Basis einmal in voller Genauigkeit vorberechnet (float16, gekappt).
Aufruf (venv, aus <WS nef>): python emb/w640/schueler.py --breite 1536 --w0 300 --schritte 45000 --name w640_a"""
import argparse, glob, json, os, sys, time
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np, jax, jax.numpy as jnp, optax
sys.path.insert(0, os.getcwd()); import nef_train as nt
jax.config.update("jax_default_matmul_precision", "tensorfloat32")  # nur 1. Schicht + Basis voll
HI = jax.lax.Precision.HIGHEST
ap = argparse.ArgumentParser()
for k, v in dict(tiefe=8, breite=1536, w0=300.0, schritte=45000, batch=1 << 17, lr=5e-4, warmup=1000, anteil_echt=0.05,
                 kappe=20.0, beta=0.5, seed=0, nmax=0, bericht=2500).items():
    ap.add_argument("--" + k, type=type(v), default=v)
ap.add_argument("--name", default=""); ap.add_argument("--ziel", default="produkt", choices=["produkt", "lehrer"])
a = ap.parse_args()
name = a.name or f"w640_d{a.tiefe}_w{a.breite}_w0{a.w0:g}_s{a.schritte}"
BJ = "ergebnisse/stufe3_hp/hp_soap_relu_d8_b3000000.json"
r = json.load(open(BJ)); z = np.load(BJ[:-5] + ".npz"); nb = len({k.split("_")[0] for k in z.files})
base_p = [{"W": jnp.asarray(z[f"{i}_W"]), "b": jnp.asarray(z[f"{i}_b"])} for i in range(nb)]
base_f = nt.make_forward(r["act"], r["w0_eff"], r.get("snake_a", 5.0), r.get("eingang", "xyz"), r.get("L", 0))
bl_f = jax.jit(lambda LL: (a.beta * jnp.maximum(jax.nn.log_softmax(base_f(base_p, LL)), -a.kappe)).astype(jnp.float16))
def basis_lp(LL):  # gekappte Log-Wahrscheinlichkeiten des Basisnetzes, volle Genauigkeit
    out = []
    with jax.default_matmul_precision("float32"):
        for i in range(0, len(LL), 1 << 20): out.append(np.asarray(bl_f(jnp.asarray(LL[i:i + (1 << 20)]))))
    return np.concatenate(out)  # auf dem Host sammeln: sonst zerstückelt der GPU-Speicher (OOM im Trainingsschritt)
t0 = time.time()
teile = sorted(glob.glob("emb/w640/pseudo_*.npz")); LO, LA, PP = [], [], []
for f in teile:
    zz = np.load(f); LO.append(zz["lon"]); LA.append(zz["lat"]); PP.append(zz["P"])
LLp_np = np.c_[np.concatenate(LO), np.concatenate(LA)].astype(np.float32); Pp_np = np.concatenate(PP); del LO, LA, PP
if a.nmax and len(Pp_np) > a.nmax:
    k = np.random.default_rng(0).choice(len(Pp_np), a.nmax, replace=False); LLp_np, Pp_np = LLp_np[k], Pp_np[k]
Bp_np = basis_lp(LLp_np); NP = len(Pp_np)
tr = np.load("data/train_5km.npz"); LLe_np = np.c_[tr["lon"], tr["lat"]].astype(np.float32)
Be_np = basis_lp(LLe_np)
print(name, "Teile", len(teile), "Pseudo-Zellen", NP, "echt", len(LLe_np), "Basis vorberechnet %.0f s" % (time.time() - t0), jax.devices(), flush=True)
p = nt.init_params(jax.random.PRNGKey(a.seed), "sin", a.tiefe, a.breite, a.w0)
p[-1]["W"] = jnp.zeros_like(p[-1]["W"])  # Start = Basisnetz
print("Korrektur-Parameter", sum(x.size for x in jax.tree_util.tree_leaves(p)), flush=True)
def korr(p, LL):
    h = nt.lonlat_xyz(LL)
    h = jnp.sin(a.w0 * (jnp.dot(h, p[0]["W"], precision=HI) + p[0]["b"]))
    for l in p[1:-1]: h = jnp.sin(h @ l["W"] + l["b"])
    return h @ p[-1]["W"] + p[-1]["b"]
def verlust(p, LLb, Pb, Bb, LLr, yr, Br):
    Bb = Bb.astype(jnp.float32); lt = jnp.log(jnp.maximum(Pb.astype(jnp.float32), 1e-4))
    T = jax.nn.softmax(lt + Bb) if a.ziel == "produkt" else jax.nn.softmax(lt)
    l1 = -(T * jax.nn.log_softmax(Bb + korr(p, LLb))).sum(-1).mean()
    l2 = optax.softmax_cross_entropy_with_integer_labels(Br.astype(jnp.float32) + korr(p, LLr), yr).mean()
    return (1 - a.anteil_echt) * l1 + a.anteil_echt * l2
lr = optax.join_schedules([optax.linear_schedule(0.0, a.lr, a.warmup),
                           optax.cosine_decay_schedule(a.lr, max(a.schritte - a.warmup, 1), 0.01)], [a.warmup])
tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr)); st = tx.init(p)
ne = int(a.batch * a.anteil_echt); npb = a.batch - ne; DLAT = 640.0 / 111320.0
@jax.jit
def schritte(p, st, key):
    def body(i, c):
        p, s, k = c; k, k1, k2, k3 = jax.random.split(k, 4)
        i1 = jax.random.randint(k1, (npb,), 0, NP); i2 = jax.random.randint(k2, (ne,), 0, len(Ye))
        LLb = LLp[i1]; jit = jax.random.uniform(k3, (npb, 2), minval=-0.5, maxval=0.5) * DLAT
        LLb = LLb + jit * jnp.stack([1 / jnp.maximum(jnp.cos(jnp.deg2rad(LLb[:, 1])), 0.2), jnp.ones(npb)], 1)
        g = jax.grad(verlust)(p, LLb, Pp[i1], Bp[i1], LLe[i2], Ye[i2], Be[i2])
        u, s = tx.update(g, s, p); return optax.apply_updates(p, u), s, k
    return jax.lax.fori_loop(0, 100, body, (p, st, key))
def region(lo, la):
    R = np.full(len(lo), "Sued-/Zentralasien", dtype=object)
    regeln = [("Antarktis", la < -60), ("Groenland", (lo > -75) & (lo < -10) & (la > 59)),
              ("Nordamerika", (lo < -30) & (la >= 13)), ("Mittel-/Suedamerika", lo < -30),
              ("Europa", (lo >= -25) & (lo < 45) & (la >= 35)), ("Nordasien/Russland", la >= 50),
              ("Naher Osten", (lo > 34) & (lo < 63) & (la >= 12)), ("Afrika", (lo >= -20) & (lo < 55) & (la < 37)),
              ("Ozeanien", (lo >= 110) & (la < -10)), ("Ost-/Suedostasien", lo >= 95)]
    frei = np.ones(len(lo), bool)
    for n, m in regeln: R[m & frei] = n; frei &= ~m
    return R
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10,20,30,40,50,60,70,80,90,95,100]); tt = pq.read_table("data/offiziell/worldcover_test.parquet")
LLo = np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32)
yo = np.searchsorted(C, tt["worldcover"].to_numpy())
te = np.load("data/test_1km_stichprobe.npz"); nk = int(os.environ.get("N1KM", 2000000))
LL1 = np.c_[te["lon"][:nk], te["lat"][:nk]].astype(np.float32); y1 = te["y"][:nk]; R1 = region(te["lon"][:nk], te["lat"][:nk])
Bo, B1 = basis_lp(LLo), basis_lp(LL1)
# erst jetzt die großen Felder zusammenhängend auf die GPU
LLp = jnp.asarray(LLp_np); Pp = jnp.asarray(Pp_np); Bp = jnp.asarray(Bp_np); del LLp_np, Pp_np, Bp_np
LLe = jnp.asarray(LLe_np); Ye = jnp.asarray(tr["y"].astype(np.int32)); Be = jnp.asarray(Be_np); Bo = jnp.asarray(Bo); B1 = jnp.asarray(B1)
kb = jax.jit(lambda p, LL, B: jnp.argmax(B.astype(jnp.float32) + korr(p, LL), -1))
def pred(p, LL, B):  # Stück für Stück und blockierend (sonst laufen alle Stücke gleichzeitig -> GPU-Speicher voll)
    return np.concatenate([np.asarray(kb(p, jnp.asarray(LL[i:i + (1 << 16)]), B[i:i + (1 << 16)])) for i in range(0, len(LL), 1 << 16)])
def bericht(po, p1):
    rep = {"offiziell": float((po == yo).mean()), "1km": float((p1 == y1).mean())}
    for rg in np.unique(R1): rep["1km_" + rg] = float((p1 == y1)[R1 == rg].mean())
    return rep
basis = bericht(np.asarray(jnp.argmax(Bo, -1)), np.asarray(jnp.argmax(B1, -1)))
print("Basis", {k: round(v * 100, 2) for k, v in basis.items()}, flush=True)
key = jax.random.PRNGKey(a.seed + 1); verlauf = []; t1 = time.time()
for s in range(0, a.schritte, 100):
    p, st, key = schritte(p, st, key)
    if s in (0, 100):
        jax.block_until_ready(p); print("Schritte bis %d: %.0f s" % (s + 100, time.time() - t1), flush=True)
    if (s + 100) % a.bericht == 0 or s + 100 >= a.schritte:
        rep = bericht(pred(p, LLo, Bo), pred(p, LL1, B1)); rep.update(schritt=s + 100, zeit=time.time() - t1); verlauf.append(rep)
        print({k: (round(v * 100, 2) if isinstance(v, float) and v <= 1 else round(v)) for k, v in rep.items()}, flush=True)
        os.makedirs("emb/schueler", exist_ok=True)
        np.savez(f"emb/schueler/{name}.npz", **{f"{i}_{k}": np.asarray(v) for i, l in enumerate(p) for k, v in l.items()})
        json.dump(dict(vars(a), name=name, act="sin", w0_eff=a.w0, eingang="xyz", basis_json=BJ, basis_kappe=a.kappe, basis_beta=a.beta, basis=basis, verlauf=verlauf),
                  open(f"emb/schueler/{name}.json", "w"), indent=1)

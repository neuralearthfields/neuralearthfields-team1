"""Mehrere regionale Hash-Grid-Experten in EINEM Prozess auf einer GPU (abwechselnde Schritte).
Je Experte eigene Tabellen + Adam; Daten (Labels) nur einmal im GPU-Speicher. Bewertung über die kombinierte Vorhersage.
Speichert w160/modelle/<name>_e<k>.pt/.json mit lon_min/lon_max (für export_experten.py).
Aufruf (aus <WS nef>/emb): python w160/experten.py --grenzen -180 27.6 180 --log2T 26 --stunden 3.8 --name x2"""
import argparse, json, math, os, sys, time, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "w160"); from gitter import Gitter
ap = argparse.ArgumentParser()
for k, v in dict(stufen=15, n0=16, F=2, log2T=26, breite=64, batch=1 << 19, lr=1e-2, lr_mlp=2e-3, stunden=3.8, bericht=1000, seed=10, rand=0.5).items():
    ap.add_argument("--" + k, type=type(v), default=v)
ap.add_argument("--grenzen", type=float, nargs="+", default=[-180.0, 27.6, 180.0]); ap.add_argument("--name", default="x2")
ap.add_argument("--ende", default="")
ap.add_argument("--labels", default="")  # Suffix des Label-Satzes, z. B. "_f8" -> w160/labels_f8*.npy
ap.add_argument("--init", nargs="*", default=[])  # Warmstart: je Experte ein Stamm (.pt) in Reihenfolge der Grenzen  # festes Ende "HH:MM" (Ortszeit, heute): Lernrate und Laufzeit richten sich danach
a = ap.parse_args(); torch.manual_seed(a.seed); dev = "cuda"; t0 = time.time()
torch.backends.cuda.matmul.allow_tf32 = True
R = 262144; ZE = 360.0 / R; K = 256; G = a.grenzen; NE = len(G) - 1
SUF = a.labels; key = np.load(f"w160/labels{SUF}_key.npy"); nval = np.load(f"w160/labels{SUF}_n.npy"); L = np.load(f"w160/labels{SUF}.npy", mmap_mode="r")
print("Labels", "w160/labels%s.npy" % SUF, flush=True)
Lg = torch.empty((len(key), K, K), dtype=torch.uint8, device=dev)
for i in range(0, len(key), 8192): Lg[i:i + 8192] = torch.from_numpy(np.ascontiguousarray(L[i:i + 8192])).to(dev)
cy = torch.tensor(key[:, 0], device=dev, dtype=torch.float64); cx = torch.tensor(key[:, 1], device=dev, dtype=torch.float64)
latm = (key[:, 0] + 0.5) * K * ZE - 90; lonm = (key[:, 1] + 0.5) * K * ZE - 180
gew_alt = torch.tensor(nval * np.cos(np.deg2rad(latm)), device=dev, dtype=torch.float32)  # Prüfstichprobe wie g1/g3
gew_cos = np.cos(np.deg2rad(latm)) * (nval > 0)
GEW = [torch.tensor(gew_cos * ((lonm >= G[k] - a.rand) & (lonm < G[k + 1] + a.rand)), device=dev, dtype=torch.float32) for k in range(NE)]
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
Xo = torch.tensor(np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32), device=dev)
yo = torch.tensor(np.searchsorted(C, tt["worldcover"].to_numpy()), device=dev)
te = np.load("../data/test_1km_stichprobe.npz"); n1 = 1000000
X1 = torch.tensor(np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32), device=dev); y1 = torch.tensor(te["y"][:n1].astype(np.int64), device=dev)
gq = torch.Generator(device=dev).manual_seed(123); nq = 500000
qi = torch.multinomial(gew_alt, nq, replacement=True, generator=gq); qr = torch.randint(K, (nq,), device=dev, generator=gq); qc = torch.randint(K, (nq,), device=dev, generator=gq)
ql = Lg[qi, qr, qc].long(); qok = ql != 255
XQ = torch.stack([(cx[qi] * K + qc + 0.5) * ZE - 180.0, (cy[qi] * K + qr + 0.5) * ZE - 90.0], 1).float()[qok]; YQ = ql[qok]
M = [Gitter(a.stufen, a.n0, a.F, a.log2T, a.breite, flaeche=True).to(dev) for _ in range(NE)]
for k, st in enumerate(a.init):
    M[k].load_state_dict(torch.load(st + ".pt", map_location=dev)); print("Warmstart", k, st, flush=True)
OPT = [torch.optim.Adam([{"params": m.tabs.parameters(), "lr": a.lr}, {"params": m.mlp.parameters(), "lr": a.lr_mlp}], betas=(0.9, 0.99), eps=1e-15, fused=True) for m in M]
nP = sum(p.numel() for m in M for p in m.parameters())
print(a.name, "Experten", NE, "Grenzen", G, "Parameter %.1f Mio. (fp16 %.0f MB)" % (nP / 1e6, nP * 2 / 1e6), "geladen %.0f s" % (time.time() - t0),
      "GPU-Speicher %.1f GB" % (torch.cuda.memory_allocated() / 1e9), flush=True)


def zustaendig(lo, k):
    if k == 0: return lo < G[1]
    if k == NE - 1: return lo >= G[k]
    return (lo >= G[k]) & (lo < G[k + 1])


@torch.no_grad()
def vorhersage(X):
    out = []
    for i in range(0, len(X), 1 << 18):
        x = X[i:i + (1 << 18)]; p = torch.zeros(len(x), dtype=torch.long, device=dev)
        for k, m in enumerate(M):
            sel = zustaendig(x[:, 0], k)
            if sel.any(): p[sel] = m(x[sel]).argmax(1)
        out.append(p)
    return torch.cat(out)


def acc(X, y): return float(vorhersage(X).eq(y).float().mean())


def stapel(k):
    ci = torch.multinomial(GEW[k], a.batch, replacement=True); r = torch.randint(K, (a.batch,), device=dev); c = torch.randint(K, (a.batch,), device=dev)
    lab = Lg[ci, r, c].long(); ok = lab != 255; u = torch.rand((a.batch, 2), device=dev, dtype=torch.float64)
    lon = (cx[ci] * K + c + u[:, 0]) * ZE - 180.0; lat = (cy[ci] * K + r + u[:, 1]) * ZE - 90.0
    return torch.stack([lon, lat], 1).float()[ok], lab[ok]


def sichern(verlauf):
    os.makedirs("w160/modelle", exist_ok=True)
    for k, m in enumerate(M):
        st = f"w160/modelle/{a.name}_e{k}"; torch.save(m.state_dict(), st + ".tmp"); os.replace(st + ".tmp", st + ".pt")
        json.dump(dict(vars(a), art="hash", flaeche=1, lon_min=G[k], lon_max=G[k + 1], verlauf=verlauf), open(st + ".json", "w"), indent=1)


budget = a.stunden * 3600
if a.ende:
    import datetime as _dt
    h, mi = map(int, a.ende.split(":")); jetzt = _dt.datetime.now(); ziel = jetzt.replace(hour=h, minute=mi, second=0, microsecond=0)
    budget = min(budget, max((ziel - jetzt).total_seconds() - 120, 600))  # 2 min Puffer fürs Speichern
    print("Laufzeit bis %s: %.2f h" % (a.ende, budget / 3600), flush=True)
s = 0; t1 = time.time(); verlauf = []; lz = 0.0
while True:
    el = time.time() - t1; fr = min(el / budget, 1.0)
    if fr >= 1.0: break
    fak = min(1.0, (s + 1) / 300) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * fr)))
    for k in range(NE):
        OPT[k].param_groups[0]["lr"] = a.lr * fak; OPT[k].param_groups[1]["lr"] = a.lr_mlp * fak
        X, Y = stapel(k); loss = nn.functional.cross_entropy(M[k](X), Y); OPT[k].zero_grad(set_to_none=True); loss.backward(); OPT[k].step()
    s += 1
    if s % 50 == 0: lz = 0.9 * lz + 0.1 * loss.item() if lz else loss.item()
    if s in (20, 200): torch.cuda.synchronize(); print("Runde", s, "%.0f s (%.3f s/Runde), GPU max %.1f GB" % (el, el / s, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    if s % a.bericht == 0:
        rep = {"schritt": s, "zeit": round(el), "verlust": round(lz, 4), "offiziell": round(acc(Xo, yo) * 100, 2), "1km": round(acc(X1, y1) * 100, 2), "lehrer_gleich": round(acc(XQ, YQ) * 100, 2)}
        verlauf.append(rep); print(rep, flush=True); sichern(verlauf)
rep = {"schritt": s, "zeit": round(time.time() - t1), "offiziell": round(acc(Xo, yo) * 100, 2), "1km": round(acc(X1, y1) * 100, 2), "lehrer_gleich": round(acc(XQ, YQ) * 100, 2), "ende": True}
verlauf.append(rep); print(rep, flush=True); sichern(verlauf)

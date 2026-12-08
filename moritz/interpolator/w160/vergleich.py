"""Gepaarter Vergleich zweier Ensembles (Summe der Logits; Stämme mit lon_min/lon_max gelten nur in ihrer Region).
Ausgabe: Genauigkeit offiziell und 1 km (600k), dazu an den Punkten, an denen A und B verschieden vorhersagen: wie oft A bzw. B recht hat
(McNemar-artig, mit z-Wert). Aufruf (aus <WS nef>/emb): python w160/vergleich.py --a st1 st2 ... --b st3 st4 ..."""
import json, sys, time, numpy as np, torch
sys.path.insert(0, "w160"); from gitter import Gitter
torch.set_num_threads(48); t0 = time.time()
args = sys.argv[1:]; ia, ib = args.index("--a"), args.index("--b"); SA, SB = args[ia + 1:ib], args[ib + 1:]
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
Xo = np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32); yo = np.searchsorted(C, tt["worldcover"].to_numpy())
te = np.load("../data/test_1km_stichprobe.npz"); n1 = 600000; X1 = np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32); y1 = te["y"][:n1].astype(np.int64)
cache = {}


@torch.no_grad()
def logits(st, X, tag):
    if (st, tag) in cache: return cache[(st, tag)]
    key_ = st
    i8 = st.endswith(":i8"); st = st[:-3] if i8 else st
    r = json.load(open(st + ".json")); m = Gitter(r["stufen"], r["n0"], r["F"], r["log2T"], r["breite"], flaeche=bool(r.get("flaeche", 0)))
    m.load_state_dict(torch.load(st + ".pt", map_location="cpu")); m.eval()
    if i8:  # wie export_experten --int8: eine Skala je Tabelle
        for t in m.tabs:
            sk = t.data.abs().amax().clamp(min=1e-12) / 127.0; t.data = torch.round(t.data / sk).clamp(-127, 127) * sk
    a, b = r.get("lon_min", -180.0), r.get("lon_max", 180.0); out = torch.zeros(len(X), 11, dtype=torch.float64)
    lo = X[:, 0]; sel = (lo >= a) if a > -180 else np.ones(len(X), bool)
    if b < 180: sel &= lo < b
    idx = np.where(sel)[0]
    for i in range(0, len(idx), 131072):
        j = idx[i:i + 131072]; out[j] = m(torch.from_numpy(X[j])).double()
    cache[(key_, tag)] = out; return out


def ens(S, X, tag): return sum(logits(s, X, tag) for s in S).argmax(1).numpy()


for tag, X, y in (("offiziell", Xo, yo), ("1km_600k", X1, y1)):
    pa, pb = ens(SA, X, tag), ens(SB, X, tag); ra, rb = pa == y, pb == y; d = pa != pb
    na, nb = int((ra & ~rb).sum()), int((rb & ~ra).sum()); z = (na - nb) / max(np.sqrt(na + nb), 1)
    print("%-10s A %.2f %% | B %.2f %% | verschieden %d: nur A richtig %d, nur B richtig %d, z(A−B) = %+.2f  (%.0f s)"
          % (tag, ra.mean() * 100, rb.mean() * 100, d.sum(), na, nb, z, time.time() - t0), flush=True)

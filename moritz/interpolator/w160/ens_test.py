"""Verbesserungen des Ensembles ohne neues Training, auf CPU:
(1) Kombination: Summe roher Logits / Summe log_softmax / Mittel der Wahrscheinlichkeiten
(2) Gewichte je Modell, (3) Koordinatennetz (ReLU 3M) mit kleinem Gewicht dazu,
(4) Mitteln über versetzte Nachbarpunkte (r Meter, 8 Richtungen + Mitte), (5) Klassen-Zuschlag (11 Werte).
Prüfung: offizieller Test (2.655) und 1 Mio. Punkte der 1-km-Stichprobe (Hälfte A zum Anpassen, Hälfte B zum Prüfen).
Aufruf (aus <WS nef>/emb): python w160/ens_test.py"""
import json, sys, time, numpy as np, torch
sys.path.insert(0, "w160"); from gitter import Gitter
sys.path.insert(0, "../team1_c99042a/moritz"); from export_onnx import Netz
torch.set_num_threads(48); t0 = time.time()
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
Xo = np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32); yo = np.searchsorted(C, tt["worldcover"].to_numpy())
te = np.load("../data/test_1km_stichprobe.npz"); n1 = 600000; X1 = np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32); y1 = te["y"][:n1].astype(np.int64)
A = np.random.default_rng(0).random(n1) < 0.5  # Hälfte A zum Anpassen, ~A zum Prüfen


def lade_gitter(st):
    r = json.load(open(st + ".json")); m = Gitter(r["stufen"], r["n0"], r["F"], r["log2T"], r["breite"], flaeche=bool(r.get("flaeche", 0)))
    m.load_state_dict(torch.load(st + ".pt", map_location="cpu")); return m.eval(), r


class Experten(torch.nn.Module):
    def __init__(self, staemme):
        super().__init__(); ms = [lade_gitter(s) for s in staemme]; self.netze = torch.nn.ModuleList([m for m, _ in ms])
        self.g = [(r["lon_min"], r["lon_max"]) for _, r in ms]
    def forward(self, x):
        out = torch.zeros(len(x), 11)
        for k, ((a, b), n) in enumerate(zip(self.g, self.netze)):
            sel = (x[:, 0] < b) if k == 0 else ((x[:, 0] >= a) if k == len(self.g) - 1 else (x[:, 0] >= a) & (x[:, 0] < b))
            if sel.any(): out[sel] = n(x[sel])
        return out


modelle = {"x2": Experten(["w160/modelle/x2_e0", "w160/modelle/x2_e1"]), "g3": lade_gitter("w160/stand/ens3_g3")[0],
           "g1": lade_gitter("w160/stand/ens3_g1")[0], "genau": lade_gitter("w160/stand/genau")[0]}
bj = "../ergebnisse/stufe3_hp/hp_soap_relu_d8_b3000000.json"; basis = Netz(json.load(open(bj)), np.load(bj[:-5] + ".npz")).eval()
print("x2 Stand", json.load(open("w160/modelle/x2_e0.json"))["verlauf"][-1], flush=True)


@torch.no_grad()
def logits(m, X):
    return torch.cat([m(torch.from_numpy(X[i:i + 131072])) for i in range(0, len(X), 131072)]).double()


def versetzt(X, r, k):  # k-te von 8 Richtungen, r in Metern
    ang = 2 * np.pi * k / 8; dla = r * np.sin(ang) / 111320.0; dlo = r * np.cos(ang) / (111320.0 * np.maximum(np.cos(np.deg2rad(X[:, 1])), 0.05))
    Y = X.copy(); Y[:, 0] += dlo.astype(np.float32); Y[:, 1] += np.float32(dla); return Y


L = {}  # (name, satz, r) -> log_softmax
for name, m in list(modelle.items()) + [("basis", basis)]:
    for satz, X in (("o", Xo), ("1", X1)):
        L[(name, satz, 0)] = torch.log_softmax(logits(m, X), 1)
        L[(name, satz, "roh")] = logits(m, X)
    print("berechnet", name, "%.0f s" % (time.time() - t0), flush=True)
for name in ("x2", "g3"):  # versetzte Abfragen nur für die beiden stärksten
    for r in (40, 80, 150):
        for satz, X in (("o", Xo), ("1", X1)):
            L[(name, satz, r)] = sum(torch.log_softmax(logits(modelle[name], versetzt(X, r, k)), 1).exp() for k in range(8)) / 8
    print("versetzt", name, "%.0f s" % (time.time() - t0), flush=True)
yo_t, y1_t = torch.from_numpy(yo), torch.from_numpy(y1)


def bewerte(tag, So, S1):
    po, p1 = So.argmax(1), S1.argmax(1)
    print("%-52s offiziell %.2f | 1 km A %.2f  B %.2f" % (tag, (po == yo_t).double().mean() * 100, (p1 == y1_t)[A].double().mean() * 100, (p1 == y1_t)[~A].double().mean() * 100), flush=True)


for n in ("x2", "g3", "g1", "genau", "basis"): bewerte("einzeln " + n, L[(n, "o", 0)], L[(n, "1", 0)])
E = ["x2", "g3", "g1", "genau"]
bewerte("Summe roher Logits (x2 g3 g1 genau)", sum(L[(n, "o", "roh")] for n in E), sum(L[(n, "1", "roh")] for n in E))
bewerte("Summe log_softmax", sum(L[(n, "o", 0)] for n in E), sum(L[(n, "1", 0)] for n in E))
bewerte("Mittel Wahrscheinlichkeiten", sum(L[(n, "o", 0)].exp() for n in E), sum(L[(n, "1", 0)].exp() for n in E))
for wx in (1.5, 2.0, 3.0):
    W = {"x2": wx, "g3": 1.0, "g1": 0.5, "genau": 0.5}
    bewerte("log_softmax gewichtet x2 %.1f g3 1 g1 .5 genau .5" % wx, sum(W[n] * L[(n, "o", 0)] for n in E), sum(W[n] * L[(n, "1", 0)] for n in E))
for wb in (0.1, 0.25, 0.5):
    bewerte("Summe log_softmax + Basisnetz × %.2f" % wb, sum(L[(n, "o", 0)] for n in E) + wb * L[("basis", "o", 0)], sum(L[(n, "1", 0)] for n in E) + wb * L[("basis", "1", 0)])
for n in ("x2", "g3"):
    for r in (40, 80, 150):
        bewerte("%s Mittel über Mitte + 8 Nachbarn in %d m" % (n, r), (L[(n, "o", 0)].exp() + L[(n, "o", r)] * 8) / 9, (L[(n, "1", 0)].exp() + L[(n, "1", r)] * 8) / 9)
# Klassen-Zuschlag auf das Summen-Ensemble, angepasst auf Hälfte A (Koordinatenabstieg)
So = sum(L[(n, "o", 0)] for n in E); S1 = sum(L[(n, "1", 0)] for n in E); b = torch.zeros(11, dtype=torch.float64)
def accA(b): return float(((S1[A] + b).argmax(1) == y1_t[A]).double().mean())
best = accA(b)
for runde in range(3):
    for c in range(11):
        for d in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0):
            bb = b.clone(); bb[c] += d; v = accA(bb)
            if v > best + 1e-5: best, b = v, bb
print("Klassen-Zuschlag", np.round(b.numpy(), 2).tolist(), flush=True)
bewerte("Summe log_softmax + Klassen-Zuschlag (auf A angepasst)", So + b, S1 + b)
print("fertig %.0f s" % (time.time() - t0))

"""Test: Hash-Grid-Tabellen als int8 (je Tabelle bzw. je Spalte eine Skala) statt fp16. Vergleicht Vorhersagen am
offiziellen Test, an 1 Mio. Punkten der 1-km-Stichprobe und die Übereinstimmung mit fp32.
Aufruf (aus <WS nef>/emb): python w160/quant_test.py w160/stand/<stamm>"""
import json, sys, time, numpy as np, torch
sys.path.insert(0, "w160"); from gitter import Gitter
torch.set_num_threads(32); t0 = time.time()
ST = sys.argv[1:]
class Grp(torch.nn.Module):
    def __init__(self, ms, gr): super().__init__(); self.ms = torch.nn.ModuleList(ms); self.gr = gr
    def forward(self, x):
        out = torch.zeros(len(x), 11)
        for k, ((a, b), m) in enumerate(zip(self.gr, self.ms)):
            sel = torch.ones(len(x), dtype=torch.bool)
            if a > -180: sel &= x[:, 0] >= a
            if b < 180: sel &= x[:, 0] < b
            if sel.any(): out[sel] = m(x[sel])
        return out
    @property
    def tabs(self): return [t for m in self.ms for t in m.tabs]
def baue():
    ms, gr = [], []
    for st in ST:
        r = json.load(open(st + ".json")); m = Gitter(r["stufen"], r["n0"], r["F"], r["log2T"], r["breite"], flaeche=bool(r.get("flaeche", 0)))
        m.load_state_dict(torch.load(st + ".pt", map_location="cpu")); ms.append(m.eval()); gr.append((r.get("lon_min", -180.0), r.get("lon_max", 180.0)))
    return Grp(ms, gr).eval()
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
Xo = torch.tensor(np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32)); yo = np.searchsorted(C, tt["worldcover"].to_numpy())
te = np.load("../data/test_1km_stichprobe.npz"); n1 = 600000; X1 = torch.tensor(np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32)); y1 = te["y"][:n1]
@torch.no_grad()
def vor(m, X): return np.concatenate([m(X[i:i + 262144]).argmax(1).numpy() for i in range(0, len(X), 262144)])
m = baue(); ro, r1 = vor(m, Xo), vor(m, X1)
print("fp32: offiziell %.2f, 1km %.2f  (%.0f s)" % ((ro == yo).mean() * 100, (r1 == y1).mean() * 100, time.time() - t0), flush=True)
for art in ("int8_tabelle", "int4_tabelle", "int4_spalte"):
    m = baue()
    with torch.no_grad():
        for t in m.tabs:
            w = t.data
            if art == "fp16": t.data = w.half().float()
            else:
                q = 127.0 if art.startswith("int8") else 7.0
                s = (w.abs().amax() if art.endswith("tabelle") else w.abs().amax(0, keepdim=True)).clamp(min=1e-12) / q
                t.data = (torch.round(w / s).clamp(-q, q) * s)
    po, p1 = vor(m, Xo), vor(m, X1)
    print("%-13s offiziell %.2f, 1km %.2f | gleich fp32: offiziell %.2f %%, 1km %.3f %%  (%.0f s)" % (art, (po == yo).mean() * 100, (p1 == y1).mean() * 100, (po == ro).mean() * 100, (p1 == r1).mean() * 100, time.time() - t0), flush=True)

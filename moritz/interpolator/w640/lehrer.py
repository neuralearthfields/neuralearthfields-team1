"""Welt 640 m, Schritt 2: Lehrer (MLP auf dem 640-m-AEF-Vektor) aus allen 5-km-Trainingspunkten in w640/roh_*.npz.
Prüfung: 2 % zurückgehalten + offizieller Test (Vektoren aus diag/ov_test.npz). Ausgabe w640/lehrer_640.pt"""
import glob, os, time, numpy as np, torch, torch.nn as nn
from neuralftw.models.products import dequantize_aef
NT = int(os.environ.get("SLURM_CPUS_PER_TASK", 16)); torch.set_num_threads(NT); torch.manual_seed(0); t0 = time.time()
NMAX = int(os.environ.get("NMAX", 3000000)); EP = float(os.environ.get("EP", 6))
I, V = [], []
for f in sorted(glob.glob("w640/roh_*.npz")):
    z = np.load(f); I.append(z["tidx"]); V.append(z["tV"])
I = np.concatenate(I); V = np.concatenate(V); I, u = np.unique(I, return_index=True); V = V[u]
tr = np.load("../data/train_5km.npz"); y = tr["y"].astype(np.int64)[I]
print("Trainingspunkte mit 640-m-Vektor:", len(I), "von", len(tr["y"]), "%.0f s" % (time.time() - t0), flush=True)
perm = np.random.default_rng(0).permutation(len(I)); va, trn = perm[:len(I) // 50], perm[len(I) // 50:][:NMAX]
X = torch.tensor(dequantize_aef(V)); Y = torch.tensor(y); trn_t = torch.tensor(trn); va_t = torch.tensor(va)
f = nn.Sequential(nn.Linear(64, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 11))
BS = 8192; steps = int(EP * len(trn) / BS); opt = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
for s in range(steps):
    b = trn_t[torch.randint(len(trn_t), (BS,))]; loss = nn.functional.cross_entropy(f(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    if s % 200 == 0: print(s, steps, "%.3f" % loss.item(), "%.0f s" % (time.time() - t0), flush=True)
f.eval(); torch.save(f.state_dict(), "w640/lehrer_640.pt")
z = np.load("diag/ov_test.npz"); Xte = z["Xte"][:, list(z["F"]).index(64)]
d = np.load("test_pts.npz"); C = np.array([10,20,30,40,50,60,70,80,90,95,100]); yt = np.searchsorted(C, d["y"])
B = np.load("test_logits_relu3m.npy").astype(np.float64); B = B - B.max(1, keepdims=True); Bl = np.clip(B - np.log(np.exp(B).sum(1, keepdims=True)), -20, 0)
with torch.no_grad():
    av = np.mean([(f(X[va_t[i:i + 200000]]).argmax(1) == Y[va_t[i:i + 200000]]).float().mean().item() for i in range(0, len(va_t), 200000)])
    L = torch.log_softmax(f(torch.tensor(dequantize_aef(Xte))), 1).numpy().astype(np.float64)
print("Lehrer 640 m: Training %d Punkte, zurückgehalten %.2f %%, offizieller Test %.2f %%, mit Basisnetz (Produkt) %.2f %%, Basisnetz %.2f %%  %.0f s"
      % (len(trn), av * 100, (L.argmax(1) == yt).mean() * 100, ((L + Bl).argmax(1) == yt).mean() * 100, (Bl.argmax(1) == yt).mean() * 100, time.time() - t0))

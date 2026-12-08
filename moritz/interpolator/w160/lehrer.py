"""Welt 160 m, Schritt 2: Lehrer (MLP auf dem 160-m-AEF-Vektor) aus allen 5-km-Trainingspunkten in w160/punkte_*.npz.
Prüfung: 2 % zurückgehalten + offizieller Test (Vektoren aus diag/ov_test.npz, Stufe 16). Ausgabe w160/lehrer_160.pt"""
import glob, os, time, numpy as np, torch, torch.nn as nn
from neuralftw.models.products import dequantize_aef
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 16))); torch.manual_seed(0); t0 = time.time()
EP = float(os.environ.get("EP", 8)); FZ = int(os.environ.get("FZ", 16)); SUF = "" if FZ == 16 else f"_f{FZ}"
I, V = [], []
for f in sorted(glob.glob(f"w160/punkte{SUF}_*.npz")):
    z = np.load(f); I.append(z["tidx"]); V.append(z["tV"])
I = np.concatenate(I); V = np.concatenate(V); I, u = np.unique(I, return_index=True); V = V[u]
tr = np.load("../data/train_5km.npz"); y = tr["y"].astype(np.int64)[I]
print("Trainingspunkte mit Vektor (Faktor %d):" % FZ, len(I), "von", len(tr["y"]), "%.0f s" % (time.time() - t0), flush=True)
perm = np.random.default_rng(0).permutation(len(I)); va, trn = perm[:len(I) // 50], perm[len(I) // 50:]
X = torch.tensor(dequantize_aef(V)); Y = torch.tensor(y); trn_t = torch.tensor(trn); va_t = torch.tensor(va)
ARCH = {"gross": (1024, 1024, 512)}
def netz(a): return nn.Sequential(nn.Linear(64, a[0]), nn.ReLU(), nn.Linear(a[0], a[1]), nn.ReLU(), nn.Linear(a[1], a[2]), nn.ReLU(), nn.Linear(a[2], 11))
Xte = torch.tensor(dequantize_aef(np.load(f"w160/test_vek_f{FZ}.npy")))
d = np.load("test_pts.npz"); C = np.array([10,20,30,40,50,60,70,80,90,95,100]); yt = np.searchsorted(C, d["y"])
BS = 8192; steps = int(EP * len(trn) / BS)
for name, arch in ARCH.items():
    f = netz(arch); opt = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for s in range(steps):
        b = trn_t[torch.randint(len(trn_t), (BS,))]; loss = nn.functional.cross_entropy(f(X[b]), Y[b]); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if s % 1000 == 0: print(name, s, steps, "%.3f" % loss.item(), "%.0f s" % (time.time() - t0), flush=True)
    f.eval(); torch.save(f.state_dict(), f"w160/lehrer_160_{name}.pt" if FZ == 16 else f"w160/lehrer{SUF}_{name}.pt")
    with torch.no_grad():
        av = np.mean([(f(X[va_t[i:i + 200000]]).argmax(1) == Y[va_t[i:i + 200000]]).float().mean().item() for i in range(0, len(va_t), 200000)])
        pt = f(Xte).argmax(1).numpy()
    print("Lehrer Faktor " + str(FZ) + " %s: Training %d Punkte, zurückgehalten %.2f %%, offizieller Test %.2f %%  %.0f s" % (name, len(trn), av * 100, (pt == yt).mean() * 100, time.time() - t0), flush=True)

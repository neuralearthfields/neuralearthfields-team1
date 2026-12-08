"""Welt 640 m, Schritt 3: Lehrer auf alle Zellen einer Aufgabe -> weiche Labels. Sichere Zellen werden ausgedünnt
(Behaltewahrscheinlichkeit q = clip(0,3 + 2,5·(1 − pmax), 0,3, 1)). Ausgabe w640/pseudo_TT.npz (lon, lat float32; P float16 [n,11])."""
import os, sys, time, numpy as np, torch, torch.nn as nn
from neuralftw.models.products import dequantize_aef
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 16))); TASK = int(sys.argv[1]); fo = f"w640/pseudo_{TASK:02d}.npz"; t0 = time.time()
if os.path.exists(fo): sys.exit(0)
f = nn.Sequential(nn.Linear(64, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 11))
f.load_state_dict(torch.load("w640/lehrer_640.pt")); f.eval()
z = np.load(f"w640/roh_{TASK:02d}.npz"); V, lon, lat = z["V"], z["lon"], z["lat"]; rng = np.random.default_rng(1000 + TASK)
LO, LA, P = [], [], []; n0 = 0
for i in range(0, len(V), 1 << 19):
    with torch.no_grad(): pr = torch.softmax(f(torch.from_numpy(dequantize_aef(V[i:i + (1 << 19)]))), 1).numpy()
    q = np.clip(0.3 + 2.5 * (1 - pr.max(1)), 0.3, 1.0); k = rng.random(len(q)) < q; n0 += len(q)
    LO.append(lon[i:i + (1 << 19)][k]); LA.append(lat[i:i + (1 << 19)][k]); P.append(pr[k].astype(np.float16))
tmp = fo + ".tmp.npz"; np.savez(tmp, lon=np.concatenate(LO), lat=np.concatenate(LA), P=np.concatenate(P)); os.replace(tmp, fo)
print("fertig", TASK, "Zellen", n0, "behalten", sum(len(x) for x in LO), "%.0f s" % (time.time() - t0))

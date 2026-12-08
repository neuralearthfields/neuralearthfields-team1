"""Vorhersagekarten (global 0,2°, Zoom Bonn 0,004°) für klein-2 und genau-5 + 5-km-Trainingslabels, PNGs."""
import os, sys, zipfile, numpy as np, onnxruntime as ort
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
FARBEN = ["#006400","#ffbb22","#ffff4c","#f096ff","#fa0000","#b4b4b4","#f0f0f0","#0064c8","#0096a0","#00cf75","#fae6a0"]
cmap = ListedColormap(FARBEN); cmap.set_bad("#dbe7f3")
tr = np.load("data/train_5km.npz")
def xyz(lon, lat):
    lo, la = np.deg2rad(lon), np.deg2rad(lat); return np.c_[np.cos(la)*np.cos(lo), np.cos(la)*np.sin(lo), np.sin(la)]
baum = cKDTree(xyz(tr["lon"], tr["lat"]))
def gitter(l0, l1, b0, b1, d):
    lo = np.arange(l0 + d/2, l1, d); la = np.arange(b1 - d/2, b0, -d); L, B = np.meshgrid(lo, la); return L, B
def land(L, B):
    dist, _ = baum.query(xyz(L.ravel(), B.ravel())); return (dist * 6371 < 4.5).reshape(L.shape)
def sitzung(pfad):
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 16))
    return ort.InferenceSession(pfad, sess_options=so, providers=["CPUExecutionProvider"])
def vorhersage(s, L, B, m):
    X = np.c_[L[m], B[m]].astype(np.float32); out = np.full(L.shape, np.nan)
    p = np.concatenate([s.run(None, {"coords": X[i:i+65536]})[0].argmax(1) for i in range(0, len(X), 65536)])
    out[m] = p; return out
def labels(L, B, m):
    d, i = baum.query(xyz(L.ravel(), B.ravel())); out = tr["y"][i].astype(float).reshape(L.shape); out[~m] = np.nan; return out
# Modelle
os.makedirs("karten/k2", exist_ok=True); zipfile.ZipFile("karten_klein2.zip").extractall("karten/k2")
if not os.path.exists("karten/g5/model.onnx"):
    zipfile.ZipFile("emb/w160/onnx/genau5.zip").extractall("karten/g5")
S = {"klein-2": sitzung("karten/k2/model.onnx"), "genau-5": sitzung("karten/g5/model.onnx")}
for name, (l0, l1, b0, b1, d) in {"global": (-180, 180, -60, 84, 0.2), "bonn": (6.4, 7.8, 50.3, 51.0, 0.002)}.items():
    L, B = gitter(l0, l1, b0, b1, d); m = land(L, B) if name == "global" else np.ones(L.shape, bool)
    karten = {"5 km training labels (nearest point)": labels(L, B, m)}
    for k, s in S.items(): karten[k] = vorhersage(s, L, B, m); print(name, k, "fertig", flush=True)
    np.savez_compressed(f"karten/{name}.npz", **{k: v for k, v in karten.items()})
    for k, v in karten.items():
        h = 7 if name == "global" else 6; w = h * (l1 - l0) / (b1 - b0) * (np.cos(np.deg2rad(50.6)) if name == "bonn" else 1)
        fig = plt.figure(figsize=(w, h), dpi=150); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
        ax.imshow(np.ma.masked_invalid(v), cmap=cmap, vmin=-0.5, vmax=10.5, interpolation="nearest", aspect="auto")
        kurz = "labels" if k.startswith("5") else k
        fn = "karten/" + name + "_" + kurz + ".png"
        fig.savefig(fn, dpi=150); plt.close(fig); print("png", fn, flush=True)

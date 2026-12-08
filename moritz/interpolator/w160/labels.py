"""Welt 160 m, Schritt 3: Lehrer-Klasse je 160-m-AEF-Zelle, umgerechnet auf ein weltweites Lon/Lat-Raster.
Raster: Zelle = 360°/262144 (0,001373°, 153 m am Äquator); ix = (lon+180)/Zelle, iy = (lat+90)/Zelle. Kacheln zu 256×256 Zellen.
Je Rasterzelle: Mitte -> UTM -> AEF-Zelle (nächster Nachbar) -> argmax des Lehrers (uint8, 255 = keine Daten).
Ausgabe w160/lab_TT.npz: key (n,2) int32 [cy, cx], lab (n,256,256) uint8. Aufruf: labels.py TASK NTASK"""
import os, sys, time, numpy as np
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_REGION="us-west-2", VSI_CACHE="TRUE",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff")
import rasterio, pyarrow.parquet as pq, torch, torch.nn as nn
from pyproj import Transformer
from concurrent.futures import ThreadPoolExecutor
from neuralftw.models.products import dequantize_aef
TASK, NTASK = int(sys.argv[1]), int(sys.argv[2]); FZ = int(sys.argv[3]) if len(sys.argv) > 3 else 16
SUF = "" if FZ == 16 else f"_f{FZ}"; KP = max(1, 16 // FZ)  # Mittelungsfenster in feinen Zellen (2 bei 80 m, 4 bei 40 m)
fo = f"w160/lab{SUF}_{TASK:02d}.npz"; t0 = time.time()
if os.path.exists(fo) and not os.environ.get("NTEST"): sys.exit(0)
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 16)))
R = 262144; ZE = 360.0 / R; K = 256
LN = os.environ.get("LEHRER", "gross"); ar = {"gross": (1024, 1024, 512), "mittel": (768, 512, 256)}[LN]
import torch.nn.functional as TF_
f = nn.Sequential(nn.Linear(64, ar[0]), nn.ReLU(), nn.Linear(ar[0], ar[1]), nn.ReLU(), nn.Linear(ar[1], ar[2]), nn.ReLU(), nn.Linear(ar[2], 11))
if os.environ.get("NTEST"): print("TESTLAUF mit Zufalls-Lehrer")
else: f.load_state_dict(torch.load(f"w160/lehrer_160_{LN}.pt" if FZ == 16 else f"w160/lehrer{SUF}_{LN}.pt"))
f.eval()
t = pq.read_table("aef_index.parquet", columns=["path", "year", "utm_zone"]).to_pydict()
jr = np.array(t["year"]) == 2021; pfad = np.array(t["path"])[jr]; zone = np.array(t["utm_zone"])[jr]
TF = {z: Transformer.from_crs(4326, (32600 if z[-1] == "N" else 32700) + int(z[:-1]), always_xy=True) for z in np.unique(zone)}
alle = np.load("w160/schwer_cogs.npy") if os.environ.get("NUR_SCHWER") else np.arange(len(pfad))  # optional nur gemischte COGs
sel = np.array_split(alle, NTASK)[TASK]  # zusammenhängend: Nachbarkacheln in derselben Aufgabe
if os.environ.get("NTEST"): sel = sel[:int(os.environ["NTEST"])]; fo = "w160/test_lab.npz"
def lade(c):
    p = pfad[c].replace("s3://", "/vsis3/"); err = None
    for v in range(4):
        try:
            with rasterio.open(p) as ds: lv = ds.overviews(1).index(FZ)
            with rasterio.open(p, overview_level=lv) as o: return c, o.read(), o.transform, o.bounds
        except Exception as e: err = e; time.sleep(3 * (v + 1))
    print("Fehler", p, repr(err)[:150], flush=True); return c, None, None, None
kach = {}; nf = 0; nz = 0
with ThreadPoolExecutor(16) as ex:
    for n, (c, a, T, bd) in enumerate(ex.map(lade, sel)):
        if a is None: nf += 1; continue
        h, w = a.shape[1:]; v = a.reshape(64, -1).T; leer = (v == -128).all(1)
        if leer.all(): continue
        with torch.no_grad():
            P = torch.cat([torch.softmax(f(torch.from_numpy(dequantize_aef(v[i:i + 262144]))), 1) for i in range(0, len(v), 262144)])
        P[torch.from_numpy(leer)] = 0; gueltig = torch.from_numpy(~leer).float()
        if KP > 1:  # Wahrscheinlichkeiten über ein KP×KP-Fenster mitteln (Schritt 1): Zelle (r, c) = Fenster ab (r, c)
            P = TF_.avg_pool2d(P.T.reshape(1, 11, h, w), KP, stride=1)[0]; G_ = TF_.avg_pool2d(gueltig.reshape(1, 1, h, w), KP, stride=1)[0, 0]
            lab = P.argmax(0).numpy().astype(np.uint8); lab[(G_ < 0.5).numpy()] = 255; h, w = lab.shape
        else:
            lab = P.argmax(1).numpy().astype(np.uint8); lab[leer] = 255; lab = lab.reshape(h, w)
        # Umriss der Kachel in Lon/Lat (Ränder abgetastet), Datumsgrenze beachten
        e = np.linspace(0, 1, 17); xs = np.r_[bd.left + e * (bd.right - bd.left), bd.left + e * (bd.right - bd.left), np.full(17, bd.left), np.full(17, bd.right)]
        ys = np.r_[np.full(17, bd.bottom), np.full(17, bd.top), bd.bottom + e * (bd.top - bd.bottom), bd.bottom + e * (bd.top - bd.bottom)]
        lo, la = TF[zone[c]].transform(xs, ys, direction="INVERSE")
        if lo.max() - lo.min() > 180: lo = np.where(lo < 0, lo + 360, lo)
        ix = np.arange(int(np.floor((lo.min() + 180) / ZE)) - 1, int(np.ceil((lo.max() + 180) / ZE)) + 2)
        iy = np.arange(max(int(np.floor((la.min() + 90) / ZE)) - 1, 0), min(int(np.ceil((la.max() + 90) / ZE)) + 2, R // 2))
        if len(ix) > 20000 or not len(iy): continue  # polnah / entartet
        LO, LA = np.meshgrid((ix + 0.5) * ZE - 180, (iy + 0.5) * ZE - 90)
        x, y = TF[zone[c]].transform(LO.ravel(), LA.ravel()); col, row = ~T * (x, y)
        col = np.floor(col - (KP - 1) / 2).astype(np.int64); row = np.floor(row - (KP - 1) / 2).astype(np.int64)  # Fenster um die Rastermitte
        g = (col >= 0) & (row >= 0) & (col < w) & (row < h); l = np.full(len(g), 255, np.uint8); l[g] = lab[row[g], col[g]]; g = l != 255
        if not g.any(): continue
        IX = (np.tile(ix, len(iy)) % R)[g]; IY = np.repeat(iy, len(ix))[g]; l = l[g]; nz += len(l)
        key = (IY // K) * 4096 + IX // K; o = np.argsort(key, kind="stable"); key, IX, IY, l = key[o], IX[o], IY[o], l[o]
        uk, st = np.unique(key, return_index=True); st = np.r_[st, len(key)]
        for j, k in enumerate(uk):
            A = kach.get(int(k))
            if A is None: A = kach[int(k)] = np.full((K, K), 255, np.uint8)
            s = slice(st[j], st[j + 1]); A[IY[s] % K, IX[s] % K] = l[s]
        if n % 100 == 0: print(n, len(sel), "Kacheln256", len(kach), "%.0f s" % (time.time() - t0), flush=True)
ks = np.array(sorted(kach)); key = np.c_[ks // 4096, ks % 4096].astype(np.int32)
tmp = fo + ".tmp.npz"; np.savez(tmp, key=key, lab=np.stack([kach[int(k)] for k in ks]) if len(ks) else np.zeros((0, K, K), np.uint8)); os.replace(tmp, fo)
print("fertig", TASK, "AEF-Kacheln", len(sel), "Fehler", nf, "Rasterzellen", nz, "Kacheln256", len(ks), "%.0f s" % (time.time() - t0))

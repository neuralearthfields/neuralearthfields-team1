"""Welt 160 m, Schritt 1: AEF-Übersicht Faktor 16 (160 m) – nur die Vektoren an den 5-km-Trainingspunkten (für den Lehrer).
Ausgabe w160/punkte_TT.npz (tidx, tV). Aufruf: punkte.py TASK NTASK"""
import os, sys, time, numpy as np
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_REGION="us-west-2", VSI_CACHE="TRUE",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff")
import rasterio, pyarrow.parquet as pq
from pyproj import Transformer
from concurrent.futures import ThreadPoolExecutor
TASK, NTASK = int(sys.argv[1]), int(sys.argv[2]); FZ = int(sys.argv[3]) if len(sys.argv) > 3 else 16
SUF = "" if FZ == 16 else f"_f{FZ}"; fo = f"w160/punkte{SUF}_{TASK:02d}.npz"; t0 = time.time()
if os.path.exists(fo): sys.exit(0)
t = pq.read_table("aef_index.parquet", columns=["path", "year", "utm_zone", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]).to_pydict()
jr = np.array(t["year"]) == 2021; pfad = np.array(t["path"])[jr]; zone = np.array(t["utm_zone"])[jr]
W, S, E, N = (np.array(t[k], float)[jr] for k in ("wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"))
tr = np.load("../data/train_5km.npz"); lo5, la5 = tr["lon"].astype(float), tr["lat"].astype(float)
o5 = np.argsort(la5); la5s = la5[o5]
TF = {z: Transformer.from_crs(4326, (32600 if z[-1] == "N" else 32700) + int(z[:-1]), always_xy=True) for z in np.unique(zone)}
sel = np.arange(len(pfad))[TASK::NTASK]
def hole(c):
    i0, i1 = np.searchsorted(la5s, [S[c], N[c]]); k = o5[i0:i1]; k = k[(lo5[k] >= W[c]) & (lo5[k] <= E[c])]
    if not len(k): return np.zeros(0, np.int32), np.zeros((0, 64), np.int8)
    p = pfad[c].replace("s3://", "/vsis3/"); err = None
    for v in range(4):
        try:
            with rasterio.open(p) as ds: lv = ds.overviews(1).index(FZ)
            with rasterio.open(p, overview_level=lv) as o: a = o.read(); T = o.transform; w, h = o.width, o.height
            break
        except Exception as e: err = e; time.sleep(3 * (v + 1))
    else:
        print("Fehler", p, repr(err)[:150], flush=True); return None
    x5, y5 = TF[zone[c]].transform(lo5[k], la5[k]); col, row = ~T * (x5, y5); col = np.floor(col).astype(int); row = np.floor(row).astype(int)
    m = (col >= 0) & (row >= 0) & (col < w) & (row < h); v = a[:, row[m], col[m]].T.copy(); g = (v != -128).any(1)
    return k[m][g].astype(np.int32), v[g]
I, V = [], []; nf = 0
with ThreadPoolExecutor(32) as ex:
    for n, r in enumerate(ex.map(hole, sel)):
        if r is None: nf += 1; continue
        I.append(r[0]); V.append(r[1])
        if n % 200 == 0: print(n, len(sel), "%.0f s" % (time.time() - t0), flush=True)
os.makedirs("w160", exist_ok=True); tmp = fo + ".tmp.npz"; np.savez(tmp, tidx=np.concatenate(I), tV=np.concatenate(V)); os.replace(tmp, fo)
print("fertig", TASK, "Kacheln", len(sel), "Fehler", nf, "Trainingspunkte", sum(len(x) for x in I), "%.0f s" % (time.time() - t0))

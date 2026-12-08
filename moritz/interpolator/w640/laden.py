"""Welt 640 m, Schritt 1: AlphaEarth-COG-Übersicht Faktor 64 (640 m, Mittelwert) für alle 2021er Kacheln.
Je Aufgabe (TASK von NTASK, verschränkt): alle gültigen Zellen (Vektor int8, lon/lat der Zellmitte) + Vektoren an den
5-km-Trainingspunkten. Ausgabe w640/roh_TT.npz (V, lon, lat, tidx, tV). Aufruf: laden.py TASK NTASK"""
import os, sys, time, numpy as np
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_REGION="us-west-2", VSI_CACHE="TRUE",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff")
import rasterio, pyarrow.parquet as pq
sys.path.insert(0, os.getcwd()); import aef_quelle  # S3 zuerst, bei Fehler Google-Bucket
from pyproj import Transformer
from concurrent.futures import ThreadPoolExecutor
TASK, NTASK = int(sys.argv[1]), int(sys.argv[2]); FZ = 64; fo = f"w640/roh_{TASK:02d}.npz"; t0 = time.time()
if os.path.exists(fo): sys.exit(0)
t = pq.read_table("aef_index.parquet", columns=["path", "year", "utm_zone", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]).to_pydict()
jr = np.array(t["year"]) == 2021; pfad = np.array(t["path"])[jr]; zone = np.array(t["utm_zone"])[jr]
W, S, E, N = (np.array(t[k], float)[jr] for k in ("wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"))
tr = np.load("../data/train_5km.npz"); lo5, la5 = tr["lon"].astype(float), tr["lat"].astype(float)
o5 = np.argsort(la5); la5s = la5[o5]  # nach Breite sortiert: schneller Vorfilter
TF = {z: Transformer.from_crs(4326, (32600 if z[-1] == "N" else 32700) + int(z[:-1]), always_xy=True) for z in np.unique(zone)}
sel = np.arange(len(pfad))[TASK::NTASK]
def hole(c):
    p = pfad[c]
    try: a, T = aef_quelle.lies(p, lambda q: aef_quelle.uebersicht(q, FZ)); h, w = a.shape[1:]
    except Exception as err:
        print("Fehler", p, repr(err)[:150], flush=True); return None
    g = (a != -128).any(0); rr, cc = np.where(g)
    x, y = T * (cc + 0.5, rr + 0.5); lon, lat = TF[zone[c]].transform(x, y, direction="INVERSE")
    V = a[:, rr, cc].T.copy()
    i0, i1 = np.searchsorted(la5s, [S[c], N[c]]); k = o5[i0:i1]; k = k[(lo5[k] >= W[c]) & (lo5[k] <= E[c])]
    if len(k):
        x5, y5 = TF[zone[c]].transform(lo5[k], la5[k]); col, row = ~T * (x5, y5); col = np.floor(col).astype(int); row = np.floor(row).astype(int)
        m = (col >= 0) & (row >= 0) & (col < w) & (row < h); m[m] &= g[row[m], col[m]]
        tidx, tV = k[m].astype(np.int32), a[:, row[m], col[m]].T.copy()
    else: tidx, tV = np.zeros(0, np.int32), np.zeros((0, 64), np.int8)
    return V, lon.astype(np.float32), lat.astype(np.float32), tidx, tV
out = [[], [], [], [], []]; nf = 0
with ThreadPoolExecutor(48) as ex:
    for n, r in enumerate(ex.map(hole, sel)):
        if r is None: nf += 1; continue
        for l, x in zip(out, r): l.append(x)
        if n % 250 == 0: print(n, len(sel), "%.0f s" % (time.time() - t0), flush=True)
os.makedirs("w640", exist_ok=True); tmp = fo + ".tmp.npz"
np.savez(tmp, V=np.concatenate(out[0]), lon=np.concatenate(out[1]), lat=np.concatenate(out[2]), tidx=np.concatenate(out[3]), tV=np.concatenate(out[4]))
os.replace(tmp, fo)
print("fertig", TASK, "Kacheln", len(sel), "Fehler", nf, "von Google", aef_quelle.ausgewichen, "Zellen", sum(len(x) for x in out[1]), "Trainingspunkte", sum(len(x) for x in out[3]), "%.0f s" % (time.time() - t0))

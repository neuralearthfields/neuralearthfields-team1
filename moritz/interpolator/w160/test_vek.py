"""AEF-Vektoren der offiziellen Testpunkte aus einer COG-Übersichtsstufe (Faktor FZ) -> w160/test_vek_f<FZ>.npy (int8, n×64)."""
import os, sys, time, numpy as np
os.environ.update(AWS_NO_SIGN_REQUEST="YES", GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_REGION="us-west-2", VSI_CACHE="TRUE",
                  GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff")
import rasterio, pyarrow.parquet as pq
from rasterio.windows import Window
from pyproj import Transformer
from concurrent.futures import ThreadPoolExecutor
FZ = int(sys.argv[1]); d = np.load("test_pts.npz"); lo, la = d["xy"][:, 0].astype(float), d["xy"][:, 1].astype(float)
t = pq.read_table("aef_index.parquet", columns=["path", "year", "utm_zone", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]).to_pydict()
jr = np.array(t["year"]) == 2021; pfad = np.array(t["path"])[jr]; zone = np.array(t["utm_zone"])[jr]
W, S, E, N = (np.array(t[k], float)[jr] for k in ("wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"))
out = np.full((len(lo), 64), -128, np.int8)
def hole(i):
    for c in np.where((lo[i] >= W) & (lo[i] <= E) & (la[i] >= S) & (la[i] <= N))[0]:
        z = zone[c]; x, y = Transformer.from_crs(4326, (32600 if z[-1] == "N" else 32700) + int(z[:-1]), always_xy=True).transform(lo[i], la[i])
        try:
            p = pfad[c].replace("s3://", "/vsis3/")
            with rasterio.open(p) as ds: lv = ds.overviews(1).index(FZ)
            with rasterio.open(p, overview_level=lv) as o:
                col, row = ~o.transform * (x, y); col, row = int(np.floor(col)), int(np.floor(row))
                if not (0 <= col < o.width and 0 <= row < o.height): continue
                v = o.read(window=Window(col, row, 1, 1))[:, 0, 0]
                if (v != -128).any(): return i, v
        except Exception: continue
    return i, None
with ThreadPoolExecutor(48) as ex:
    for i, v in ex.map(hole, range(len(lo))):
        if v is not None: out[i] = v
np.save(f"w160/test_vek_f{FZ}.npy", out); print("Testvektoren Faktor", FZ, "gültig", int((out != -128).any(1).sum()), "von", len(lo))

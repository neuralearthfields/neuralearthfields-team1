"""Wählt die AlphaEarth-COGs (2021) mit der stärksten Mischung der 80-m-Labels aus: Mischung einer 256er-Rasterkachel = 1 − Anteil der
häufigsten Klasse; je COG der Mittelwert über die Rasterkacheln in seiner WGS84-Hülle. Ausgabe w160/schwer_cogs.npy (Indizes in der 2021-Liste)
für den Anteil ANTEIL (Standard 0,3) der COGs mit der höchsten Mischung."""
import sys, numpy as np, pyarrow.parquet as pq
ANTEIL = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
K = 256; ZE = 360 / 262144
key = np.load("w160/labels_f8_key.npy"); L = np.load("w160/labels_f8.npy", mmap_mode="r")
rein = np.zeros(len(key))
for i in range(0, len(key), 4000):
    b = np.asarray(L[i:i + 4000]).reshape(-1, K * K)
    for j, row in enumerate(b):
        c = np.bincount(row[row != 255], minlength=11); rein[i + j] = c.max() / max(c.sum(), 1)
lat0 = key[:, 0] * K * ZE - 90; lon0 = key[:, 1] * K * ZE - 180
t = pq.read_table("aef_index.parquet", columns=["year", "wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"]).to_pydict()
jr = np.array(t["year"]) == 2021
W, S, E, N = (np.array(t[k], float)[jr] for k in ("wgs84_west", "wgs84_south", "wgs84_east", "wgs84_north"))
o = np.argsort(lat0); lat_s = lat0[o]; mix = np.full(len(W), -1.0)
for c in range(len(W)):
    a, b = np.searchsorted(lat_s, [S[c] - K * ZE, N[c]]); k = o[a:b]; k = k[(lon0[k] >= W[c] - K * ZE) & (lon0[k] <= E[c])]
    if len(k): mix[c] = 1 - rein[k].mean()
gueltig = np.where(mix >= 0)[0]; n = int(len(gueltig) * ANTEIL)
wahl = gueltig[np.argsort(-mix[gueltig])[:n]]
np.save("w160/schwer_cogs.npy", np.sort(wahl))
print("COGs mit Labels %d, ausgewählt %d (Anteil %.2f), Mischung dort im Mittel %.3f, sonst %.3f" % (len(gueltig), n, ANTEIL, mix[wahl].mean(), mix[np.setdiff1d(gueltig, wahl)].mean()))

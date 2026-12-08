import numpy as np, sys
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4
K = 256; ZE = 360 / 262144; key = np.load("w160/labels_key.npy"); n = np.load("w160/labels_n.npy")
lat = (key[:, 0] + 0.5) * K * ZE - 90; lon = (key[:, 1] + 0.5) * K * ZE - 180; w = n * np.cos(np.deg2rad(lat))
o = np.argsort(lon); c = np.cumsum(w[o]) / w.sum()
g = [-180.0] + [float(np.round(lon[o][np.searchsorted(c, q / N)], 1)) for q in range(1, N)] + [180.0]
print("Grenzen", g)
for a, b in zip(g[:-1], g[1:]):
    m = (lon >= a) & (lon < b); print("%7.1f..%7.1f  Fläche %.3f  Zellen %.2f Mrd." % (a, b, w[m].sum() / w.sum(), n[m].sum() / 1e9))

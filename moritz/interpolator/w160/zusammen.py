"""Welt 160 m, Schritt 4: lab_TT.npz zusammenführen -> w160/labels.npy (n,256,256 uint8), w160/labels_key.npy (n,2: cy, cx),
w160/labels_n.npy (gültige Zellen je Kachel). Gleiche Kachel aus mehreren Aufgaben: Lücken (255) gegenseitig füllen."""
import glob, time, numpy as np
import sys
SUF = sys.argv[1] if len(sys.argv) > 1 else ""
t0 = time.time(); K = 256; fs = sorted(glob.glob(f"w160/lab{SUF}_*.npz")); keys = []
for f in fs: keys.append(np.load(f)["key"])
allk = np.unique(np.concatenate(keys)[:, 0].astype(np.int64) * 4096 + np.concatenate(keys)[:, 1])
print(len(fs), "Dateien,", len(allk), "Kacheln -> %.1f GB" % (len(allk) * K * K / 1e9), flush=True)
BASIS = sys.argv[2] if len(sys.argv) > 2 else ""  # optional: Label-Satz, über den die neuen Labels gelegt werden (z. B. _f8)
if BASIS:
    bk = np.load(f"w160/labels{BASIS}_key.npy").astype(np.int64); bk = bk[:, 0] * 4096 + bk[:, 1]; allk = np.union1d(allk, bk)
L = np.lib.format.open_memmap(f"w160/labels{SUF}.npy", mode="w+", dtype=np.uint8, shape=(len(allk), K, K)); L[:] = 255
if BASIS:  # erst die Basis einsetzen, die neuen Labels überschreiben danach (nur gültige Zellen)
    LB = np.load(f"w160/labels{BASIS}.npy", mmap_mode="r"); pb = np.searchsorted(allk, bk)
    for i0 in range(0, len(pb), 4000): L[pb[i0:i0 + 4000]] = LB[i0:i0 + 4000]
    print("Basis", BASIS, "eingesetzt", flush=True)
for f in fs:
    z = np.load(f); k = z["key"][:, 0].astype(np.int64) * 4096 + z["key"][:, 1]; pos = np.searchsorted(allk, k); lab = z["lab"]
    for i0 in range(0, len(pos), 2000):
        p = pos[i0:i0 + 2000]; alt = L[p]; neu = lab[i0:i0 + 2000]; L[p] = np.where(neu != 255, neu, alt) if BASIS else np.where(alt == 255, neu, alt)
    print(f, "%.0f s" % (time.time() - t0), flush=True)
L.flush(); n = np.array([(L[i:i + 4000] != 255).sum((1, 2)) for i in range(0, len(allk), 4000)], dtype=object)
n = np.concatenate([np.asarray(x) for x in n]).astype(np.int64)
np.save(f"w160/labels{SUF}_key.npy", np.c_[allk // 4096, allk % 4096].astype(np.int32)); np.save(f"w160/labels{SUF}_n.npy", n)
print("fertig: Kacheln", len(allk), "gültige Rasterzellen %.2f Mrd." % (n.sum() / 1e9), "Klassenanteile", np.round(np.bincount(L[::50].ravel(), minlength=256)[:11] / max((L[::50] != 255).sum(), 1), 3), "%.0f s" % (time.time() - t0))

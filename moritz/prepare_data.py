"""Builds the training/test arrays used by nef_train.py from the official competition parquet files.

data/train_5km.npz : point_id, lon, lat, y (class index 0..10) for all 5,504,940 training points
data/test_notebook.npz : lon, lat, y, dist_km (to nearest training point), nn_y (1-NN class) for the
                         starter-notebook test points. Only used for evaluation, never for training.
Usage: python prepare_data.py <worldcover_train.parquet> <worldcover_test.parquet> [out_dir]
"""
import sys
from pathlib import Path
import numpy as np, pyarrow.compute as pc, pyarrow.parquet as pq
from scipy.spatial import cKDTree

CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100])


def read(path, ids=False):
    cols = ["worldcover", "geometry"] + (["point_id"] if ids else [])
    t = pq.read_table(path, columns=cols)
    lon = pc.struct_field(t["geometry"], "x").to_numpy(); lat = pc.struct_field(t["geometry"], "y").to_numpy()
    y = np.searchsorted(CODES, t["worldcover"].to_numpy()).astype(np.uint8)
    return lon, lat, y, (t["point_id"].to_numpy() if ids else None)


def xyz(lon, lat):
    lo, la = np.deg2rad(lon), np.deg2rad(lat)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def main():
    out = Path(sys.argv[3] if len(sys.argv) > 3 else "data"); out.mkdir(parents=True, exist_ok=True)
    lon, lat, y, pid = read(sys.argv[1], ids=True)
    np.savez(out / "train_5km.npz", pid=pid, lon=lon, lat=lat, y=y)
    tl, tb, ty, _ = read(sys.argv[2])
    d, i = cKDTree(xyz(lon, lat)).query(xyz(tl, tb))
    np.savez(out / "test_notebook.npz", lon=tl, lat=tb, y=ty, dist_km=2 * np.arcsin(d / 2) * 6371.0, nn_y=y[i])
    print(f"train {len(y):,} points, test {len(ty):,} points, 1-NN test accuracy {np.mean(y[i] == ty):.4f}")


if __name__ == "__main__":
    main()

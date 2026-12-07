"""Bewertet ONNX-Abgaben (ZIP oder .onnx) genau wie das Starter-Notebook (Zellen 5, 16, 18).

Daten wie WorldCoverDataset (worldcover/geometry, float32-Koordinaten, searchsorted über die Klassencodes),
P = stored_values (Initializer + Tensor-Attribute), E = Fehler auf allen Trainingspunkten,
Testgenauigkeit auf worldcover_test.parquet. Vorhersage mit onnxruntime (wie der Abgabeserver),
nicht mit dem Torch-Modell. Dazu die Referenzen des Notebooks (1-NN, Mehrheitsklasse).
Aufruf: score_notebook.py <train.parquet> <test.parquet> <abgabe.zip|.onnx> ...
"""
import io, math, os, sys, zipfile
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, pyarrow.compute as pc, pyarrow.parquet as pq, torch

CODES = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], dtype="uint8")


def lade(path):  # wie WorldCoverDataset.__init__
    t = pq.read_table(path, columns=["worldcover", "geometry"])
    lon = pc.struct_field(t["geometry"], "x").to_numpy(); lat = pc.struct_field(t["geometry"], "y").to_numpy()
    return np.column_stack((lon, lat)).astype("float32"), np.searchsorted(CODES, t["worldcover"].to_numpy())


def stored_values_graph(graph):  # wie stored_values im Notebook
    tensors = list(graph.initializer) + [a.t for n in graph.node for a in n.attribute
                                         if a.type == onnx.AttributeProto.TENSOR]
    return sum(math.prod(t.dims) for t in tensors)


def nearest_neighbour(tr_xy, tr_y, te_xy, device, chunk_size=16):  # wie im Notebook
    def unit_vectors(coords):
        lon, lat = torch.deg2rad(torch.from_numpy(coords).double()).T
        return torch.stack((lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()), 1).float().to(device)
    ref = unit_vectors(tr_xy)
    with torch.inference_mode():
        idx = torch.cat([((q[:, None] - ref) ** 2).sum(-1).argmin(1).cpu() for q in unit_vectors(te_xy).split(chunk_size)])
    return tr_y[idx.numpy()]


def main():
    tr_xy, tr_y = lade(sys.argv[1]); te_xy, te_y = lade(sys.argv[2])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn = nearest_neighbour(tr_xy, tr_y, te_xy, dev)
    maj = int(np.bincount(tr_y).argmax())
    print(f"Referenzen: 1-NN Test {np.mean(nn == te_y):.4f}, Mehrheitsklasse Test {np.mean(te_y == maj):.4f}, "
          f"Mehrheitsklasse E {len(tr_y) - np.bincount(tr_y).max():,}", flush=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
    print("| Abgabe | ZIP MB | P | E | P + E² | Genauigkeit Training | Test (Notebook) |")
    print("|---|--:|--:|--:|--:|--:|--:|")
    for f in sys.argv[3:]:
        f = Path(f)
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z:
                assert z.namelist()[0] == "model.onnx", z.namelist()
                raw = z.read("model.onnx")
            mb = f.stat().st_size / 1e6
        else:
            raw = f.read_bytes(); mb = float("nan")
        m = onnx.load_from_string(raw)
        assert [i.name for i in m.graph.input] == ["coords"] and [o.name for o in m.graph.output] == ["logits"]
        P = stored_values_graph(m.graph)
        s = ort.InferenceSession(raw, sess_options=so, providers=["CPUExecutionProvider"])
        pr = lambda X: np.concatenate([s.run(None, {"coords": X[i:i + (1 << 18)]})[0].argmax(1)
                                       for i in range(0, len(X), 1 << 18)])
        E = int((pr(tr_xy) != tr_y).sum()); acc_te = float(np.mean(pr(te_xy) == te_y))
        print(f"| {f.stem} | {mb:.2f} | {P:,} | {E:,} | {P + E * E:,} | {1 - E / len(tr_y):.4f} | {acc_te:.4f} |", flush=True)


if __name__ == "__main__":
    main()

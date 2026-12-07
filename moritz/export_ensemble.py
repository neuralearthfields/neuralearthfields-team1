"""Exports an ensemble of trained nef_train models as one ONNX submission.

The graph runs every member on the input coordinates, averages the softmax probabilities and returns
log(mean probability) as `logits` [batch, 11]. Checks E with onnxruntime like export_onnx.py.
Usage: python export_ensemble.py <out.onnx> <result1.json> <result2.json> ...
"""
import json, os, sys, zipfile
from pathlib import Path
import numpy as np, onnxruntime as ort, torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import Netz, stored_values


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, coords):
        p = torch.stack([torch.softmax(m(coords), -1) for m in self.members]).mean(0)
        return torch.log(p.clamp_min(1e-12))


def main():
    ziel = Path(sys.argv[1]); laeufe = [Path(f) for f in sys.argv[2:]]
    rs = [json.loads(f.read_text()) for f in laeufe]
    m = Ensemble([Netz(r, np.load(f.with_suffix(".npz"))).eval() for r, f in zip(rs, laeufe)]).eval()
    torch.onnx.export(m, (torch.zeros(2, 2),), ziel, input_names=["coords"], output_names=["logits"],
                      dynamic_axes={"coords": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False, opset_version=17)
    P = stored_values(ziel)
    tr = np.load(Path(rs[0]["daten"]) / "train_5km.npz")
    X = np.c_[tr["lon"], tr["lat"]].astype(np.float32); y = tr["y"]
    so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    s = ort.InferenceSession(str(ziel), sess_options=so, providers=["CPUExecutionProvider"])
    pred = np.concatenate([s.run(None, {"coords": X[i:i + (1 << 18)]})[0].argmax(1) for i in range(0, len(y), 1 << 18)])
    E = int((pred != y).sum())
    with zipfile.ZipFile(ziel.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as zf:
        zf.write(ziel, arcname="model.onnx")
    print(json.dumps({"members": [r["name"] for r in rs], "P_onnx": P, "E_onnx": E, "acc_train": 1 - E / len(y)}))


if __name__ == "__main__":
    main()

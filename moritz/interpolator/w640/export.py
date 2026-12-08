"""Welt-Schüler (w640/schueler.py) -> ONNX-Abgabe: logits = max(log_softmax(Basis(coords)), -KAPPE) + Korrektur(coords).
Prüft mit onnxruntime am offiziellen Test (und mit --E an allen 5-km-Trainingspunkten).
Aufruf (aus <WS nef>, venv): python emb/w640/export.py <schueler.json> <ziel.onnx> [--E]"""
import json, os, sys, zipfile
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch, pyarrow.parquet as pq, pyarrow.compute as pc
from torch import nn
sys.path.insert(0, "team1_c99042a/moritz")
from export_onnx import Netz, stored_values
class Schueler(nn.Module):
    def __init__(self, basis, korr, kappe, beta):
        super().__init__(); self.basis, self.korr, self.kappe, self.beta = basis, korr, kappe, beta
    def forward(self, coords):
        return self.beta * torch.log_softmax(self.basis(coords), 1).clamp(min=-self.kappe) + self.korr(coords)
rj, ziel = Path(sys.argv[1]), Path(sys.argv[2]); r = json.loads(rj.read_text())
bj = Path(r["basis_json"]); basis = Netz(json.loads(bj.read_text()), np.load(bj.with_suffix(".npz")))
m = Schueler(basis, Netz(r, np.load(rj.with_suffix(".npz"))), float(r["basis_kappe"]), float(r.get("basis_beta", 1.0))).eval()
ziel.parent.mkdir(parents=True, exist_ok=True)
torch.onnx.export(m, (torch.zeros(2, 2),), ziel, input_names=["coords"], output_names=["logits"],
                  dynamic_axes={"coords": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False, opset_version=17)
so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
s = ort.InferenceSession(str(ziel), sess_options=so, providers=["CPUExecutionProvider"])
lauf = lambda X: np.concatenate([s.run(None, {"coords": X[i:i + (1 << 17)]})[0].argmax(1) for i in range(0, len(X), 1 << 17)])
C = np.array([10,20,30,40,50,60,70,80,90,95,100]); tt = pq.read_table("data/offiziell/worldcover_test.parquet")
Xo = np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32)
yo = np.searchsorted(C, tt["worldcover"].to_numpy()); po = lauf(Xo)
te = np.load("data/test_1km_stichprobe.npz"); n1 = 200000; X1 = np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32); p1 = lauf(X1)
out = {"schueler": r.get("name"), "P": stored_values(ziel), "test_offiziell": round(float((po == yo).mean()), 4),
       "1km_200k": round(float((p1 == te["y"][:n1]).mean()), 4), "letzter_jax_stand": (r.get("verlauf") or [{}])[-1]}
if "--E" in sys.argv:
    tr = np.load("data/train_5km.npz"); out["E"] = int((lauf(np.c_[tr["lon"], tr["lat"]].astype(np.float32)) != tr["y"]).sum())
zipn = ziel.with_suffix(".zip")
with zipfile.ZipFile(zipn, "w", zipfile.ZIP_STORED) as zf: zf.write(ziel, arcname="model.onnx")
out["zip_MB"] = round(zipn.stat().st_size / 1e6, 2); print(json.dumps(out))

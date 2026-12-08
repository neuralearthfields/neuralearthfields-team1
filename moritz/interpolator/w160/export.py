"""Gitter-Schüler -> ONNX-Abgabe (Tabellen als float16, im Graphen nach dem Nachschlagen auf float32 gewandelt).
Prüft mit onnxruntime gegen PyTorch am offiziellen Test und an 200k Punkten der 1-km-Stichprobe.
Aufruf (aus <WS nef>/emb, uv): python w160/export.py w160/modelle/g1 w160/onnx/g1.onnx [--E]"""
import json, os, sys, zipfile, numpy as np, torch, onnxruntime as ort
sys.path.insert(0, "w160"); from gitter import Gitter, Fourier
stamm, ziel = sys.argv[1], sys.argv[2]; r = json.load(open(stamm + ".json"))
art = r.get("art", "hash")
m = Gitter(r["stufen"], r["n0"], r["F"], r["log2T"], r["breite"], halb=True, flaeche=bool(r.get("flaeche", 0))) if art == "hash" else Fourier(r["nfreq"], r["lmin_km"], r["lmax_km"], r["mlp_breite"], r["mlp_tiefe"], r["seed"])
sd = torch.load(stamm + ".pt", map_location="cpu"); m.load_state_dict(sd); m.eval()
if art == "hash":
    for i in range(len(m.tabs)): m.tabs[i] = torch.nn.Parameter(m.tabs[i].data.half(), requires_grad=False)
os.makedirs(os.path.dirname(ziel), exist_ok=True)
torch.onnx.export(m, (torch.zeros(2, 2),), ziel, input_names=["coords"], output_names=["logits"],
                  dynamic_axes={"coords": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False, opset_version=17)

print("Datei %.1f MB" % (os.path.getsize(ziel) / 1e6), flush=True)
so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
s = ort.InferenceSession(ziel, sess_options=so, providers=["CPUExecutionProvider"])
lauf = lambda X: np.concatenate([s.run(None, {"coords": X[i:i + (1 << 17)]})[0].argmax(1) for i in range(0, len(X), 1 << 17)])
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10,20,30,40,50,60,70,80,90,95,100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
Xo = np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32); yo = np.searchsorted(C, tt["worldcover"].to_numpy())
te = np.load("../data/test_1km_stichprobe.npz"); n1 = 1000000; X1 = np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32)  # gleiche Punkte wie im Training
po, p1 = lauf(Xo), lauf(X1)
with torch.no_grad(): qo = m(torch.tensor(Xo)).argmax(1).numpy(); q1 = np.concatenate([m(torch.tensor(X1[i:i + 262144])).argmax(1).numpy() for i in range(0, n1, 262144)])
if art == "hash":  # Vergleich mit den fp32-Tabellen (Verlust durch fp16)
    m32 = Gitter(r["stufen"], r["n0"], r["F"], r["log2T"], r["breite"], flaeche=bool(r.get("flaeche", 0))); m32.load_state_dict(sd); m32.eval()
    with torch.no_grad(): f1 = np.concatenate([m32(torch.tensor(X1[i:i + 262144])).argmax(1).numpy() for i in range(0, n1, 262144)]); fo = m32(torch.tensor(Xo)).argmax(1).numpy()
    print("fp32: offiziell %.2f, 1km %.2f | fp16: offiziell %.2f, 1km %.2f" % ((fo == yo).mean() * 100, (f1 == te["y"][:n1]).mean() * 100, (qo == yo).mean() * 100, (q1 == te["y"][:n1]).mean() * 100), flush=True)
out = {"modell": stamm, "test_offiziell_onnx": round(float((po == yo).mean()) * 100, 2), "1km_1M_onnx": round(float((p1 == te["y"][:n1]).mean()) * 100, 2),
       "gleich_torch_offiziell": round(float((po == qo).mean()) * 100, 3), "gleich_torch_1km": round(float((p1 == q1).mean()) * 100, 3), "letzter_stand": (r.get("verlauf") or [{}])[-1]}
if "--E" in sys.argv:
    tr = np.load("../data/train_5km.npz"); out["E"] = int((lauf(np.c_[tr["lon"], tr["lat"]].astype(np.float32)) != tr["y"]).sum())
zipn = ziel[:-5] + ".zip"
with zipfile.ZipFile(zipn, "w", zipfile.ZIP_STORED) as zf: zf.write(ziel, arcname="model.onnx")
out["zip_MB"] = round(os.path.getsize(zipn) / 1e6, 1); print(json.dumps(out))

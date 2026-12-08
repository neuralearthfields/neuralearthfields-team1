"""Regionale Hash-Grid-Experten -> eine ONNX-Abgabe mit externen Gewichten (model.onnx + model.onnx.data, ZIP gespeichert).
Jeder Experte gilt für lon in [lon_min, lon_max) aus seiner JSON; Ausgabe = Logits des zuständigen Experten.
Prüft onnxruntime gegen PyTorch (fp16-Tabellen) am offiziellen Test und an 1 Mio. Punkten der 1-km-Stichprobe.
Aufruf (aus <WS nef>/emb): python w160/export_experten.py <ziel_ordner> <stamm1> <stamm2> ..."""
import json, os, sys, zipfile, numpy as np, torch, onnx, onnxruntime as ort
sys.path.insert(0, "w160"); from gitter import Gitter
args = [x for x in sys.argv[1:] if not x.startswith("--")]; INT8 = "--int8" in sys.argv
ziel, staemme = args[0], args[1:]
class Experten(torch.nn.Module):
    def __init__(self, netze, grenzen):
        super().__init__(); self.netze = torch.nn.ModuleList(netze); self.grenzen = grenzen
    def forward(self, coords):
        lon = coords[:, 0:1]; out = 0
        for (a, b), n in zip(self.grenzen, self.netze):
            m = ((lon >= a) & (lon < b)) if b < 180 else (lon >= a)
            if a <= -180: m = (lon < b)
            out = out + m.to(torch.float32) * n(coords)
        return out
netze, grenzen = [], []
for st in staemme:
    i8 = INT8 or st.endswith(":i8"); st = st[:-3] if st.endswith(":i8") else st  # Suffix :i8 = nur dieser Stamm int8
    r = json.load(open(st + ".json")); m = Gitter(r["stufen"], r["n0"], r["F"], r["log2T"], r["breite"], halb=True, flaeche=bool(r.get("flaeche", 0)))
    m.load_state_dict(torch.load(st + ".pt", map_location="cpu"))
    if i8:  # je Tabelle eine Skala, Werte als int8 (halbe Größe gegenüber fp16, getestet: −0,06 Punkte)
        sk = []
        for i in range(len(m.tabs)):
            w = m.tabs[i].data; s_ = (w.abs().amax().clamp(min=1e-12) / 127.0).float()
            m.tabs[i] = torch.nn.Parameter(torch.round(w / s_).clamp(-127, 127).to(torch.int8), requires_grad=False); sk.append(torch.nn.Parameter(s_.reshape(1), requires_grad=False))
        m.skalen = torch.nn.ParameterList(sk)
    else:
        for i in range(len(m.tabs)): m.tabs[i] = torch.nn.Parameter(m.tabs[i].data.half(), requires_grad=False)
    netze.append(m.eval()); grenzen.append((r.get("lon_min", -180.0), r.get("lon_max", 180.0))); print(st, grenzen[-1], flush=True)
M = Experten(netze, grenzen).eval(); os.makedirs(ziel, exist_ok=True)
roh = os.path.join(ziel, "roh"); os.makedirs(roh, exist_ok=True)
torch.onnx.export(M, (torch.zeros(2, 2),), os.path.join(roh, "model.onnx"), input_names=["coords"], output_names=["logits"],
                  dynamic_axes={"coords": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False, opset_version=17)
mo = onnx.load(os.path.join(roh, "model.onnx"))  # lädt auch evtl. verstreute externe Daten
for f in ["model.onnx", "model.onnx.data"]:
    if os.path.exists(os.path.join(ziel, f)): os.remove(os.path.join(ziel, f))
onnx.save_model(mo, os.path.join(ziel, "model.onnx"), save_as_external_data=True, all_tensors_to_one_file=True, location="model.onnx.data", size_threshold=1024)
del mo
for f in os.listdir(roh): os.remove(os.path.join(roh, f))
os.rmdir(roh)
print("Dateien", {f: round(os.path.getsize(os.path.join(ziel, f)) / 1e6, 1) for f in os.listdir(ziel)}, flush=True)
so = ort.SessionOptions(); so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
s = ort.InferenceSession(os.path.join(ziel, "model.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
lauf = lambda X: np.concatenate([s.run(None, {"coords": X[i:i + (1 << 17)]})[0].argmax(1) for i in range(0, len(X), 1 << 17)])
import pyarrow.parquet as pq, pyarrow.compute as pc
C = np.array([10,20,30,40,50,60,70,80,90,95,100]); tt = pq.read_table("../data/offiziell/worldcover_test.parquet")
Xo = np.c_[pc.struct_field(tt["geometry"], "x").to_numpy(), pc.struct_field(tt["geometry"], "y").to_numpy()].astype(np.float32); yo = np.searchsorted(C, tt["worldcover"].to_numpy())
te = np.load("../data/test_1km_stichprobe.npz"); n1 = 1000000; X1 = np.c_[te["lon"][:n1], te["lat"][:n1]].astype(np.float32)
po, p1 = lauf(Xo), lauf(X1)
with torch.no_grad(): qo = M(torch.tensor(Xo)).argmax(1).numpy(); q1 = np.concatenate([M(torch.tensor(X1[i:i + 262144])).argmax(1).numpy() for i in range(0, n1, 262144)])
zipn = ziel.rstrip("/") + ".zip"
with zipfile.ZipFile(zipn, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
    zf.write(os.path.join(ziel, "model.onnx"), arcname="model.onnx"); zf.write(os.path.join(ziel, "model.onnx.data"), arcname="model.onnx.data")
print(json.dumps({"experten": staemme, "test_offiziell_onnx": round(float((po == yo).mean()) * 100, 2), "1km_1M_onnx": round(float((p1 == te["y"][:n1]).mean()) * 100, 2),
                  "gleich_torch_offiziell": round(float((po == qo).mean()) * 100, 3), "gleich_torch_1km": round(float((p1 == q1).mean()) * 100, 3), "zip_MB": round(os.path.getsize(zipn) / 1e6, 1)}))

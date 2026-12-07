"""Exportiert ein trainiertes nef_train-Modell (npz + json) als ONNX im Abgabeformat und prüft es.

Eingang `coords` float32 [batch, 2] (lon, lat in Grad), Ausgang `logits` [batch, 11].
Eingang xyz oder Kugelflächenfunktionen (--eingang sh, kugelfl.py; als Rechenoperationen im Graphen).
P wird wie im Starter-Notebook gezählt (Initializer + Konstanten-Tensoren in Knoten).
Aufruf: export_onnx.py <ergebnis.json> <ziel.onnx>
"""
import json, math, os, sys, zipfile
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kugelfl import sh_merkmale

GATED = {"glu": torch.sigmoid, "reglu": torch.relu, "geglu": nn.functional.gelu, "swiglu": nn.functional.silu}


class Netz(nn.Module):
    def __init__(self, r, z):
        super().__init__()
        self.act, self.w0, self.a = r["act"], r["w0_eff"], r.get("snake_a", 5.0)
        self.eingang, self.L = r.get("eingang", "xyz"), r.get("L", 0)
        n = len({k.split("_")[0] for k in z.files})
        self.lin = nn.ModuleList()
        for i in range(n):
            W, b = z[f"{i}_W"], z[f"{i}_b"]
            l = nn.Linear(*W.shape)
            l.weight.data = torch.tensor(W.T, dtype=torch.float32); l.bias.data = torch.tensor(b, dtype=torch.float32)
            self.lin.append(l)

    def f(self, x):
        a = self.act
        if a == "relu": return torch.relu(x)
        if a in ("silu", "swish"): return nn.functional.silu(x)
        if a == "gelu": return nn.functional.gelu(x)
        if a == "tanh": return torch.tanh(x)
        if a == "mish": return x * torch.tanh(nn.functional.softplus(x))
        if a == "sin": return torch.sin(x)
        if a == "finer": return torch.sin((x.abs() + 1) * x)
        if a == "gauss": return torch.exp(-0.5 * x * x)
        if a == "snake": return x + torch.sin(self.a * x) ** 2 / self.a
        raise ValueError(a)

    def forward(self, coords):
        if self.eingang == "sh":
            h = sh_merkmale(coords[:, 0], coords[:, 1], self.L, torch)
        else:
            r = coords * (math.pi / 180)
            lon, lat = r[:, 0:1], r[:, 1:2]
            h = torch.cat([lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()], 1)
        for i, l in enumerate(self.lin[:-1]):
            z = l(h)
            if i == 0 and self.act in ("sin", "finer", "gauss"):
                z = z * self.w0
            if self.act in GATED:
                u, v = z.chunk(2, -1)
                h = GATED[self.act](u) * v
            else:
                h = self.f(z)
        return self.lin[-1](h)


def stored_values(path):  # wie im Starter-Notebook
    g = onnx.load(path, load_external_data=False).graph
    t = list(g.initializer) + [a.t for n in g.node for a in n.attribute if a.type == onnx.AttributeProto.TENSOR]
    return sum(math.prod(x.dims) for x in t)


def main():
    rj = Path(sys.argv[1]); ziel = Path(sys.argv[2])
    r = json.loads(rj.read_text()); z = np.load(rj.with_suffix(".npz"))
    m = Netz(r, z).eval()
    torch.onnx.export(m, (torch.zeros(2, 2),), ziel, input_names=["coords"], output_names=["logits"],
                      dynamic_axes={"coords": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False, opset_version=17)
    P = stored_values(ziel)
    tr = np.load(Path(r["daten"]) / "train_5km.npz")
    X = np.c_[tr["lon"], tr["lat"]].astype(np.float32); y = tr["y"]
    so = ort.SessionOptions()  # feste Threadzahl, sonst Affinitätsfehler auf Slurm-Knoten
    so.intra_op_num_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    s = ort.InferenceSession(str(ziel), sess_options=so, providers=["CPUExecutionProvider"])
    pred = np.concatenate([s.run(None, {"coords": X[i:i + (1 << 20)]})[0].argmax(1) for i in range(0, len(y), 1 << 20)])
    E = int((pred != y).sum())
    with zipfile.ZipFile(ziel.with_suffix(".zip"), "w", zipfile.ZIP_STORED) as zf:
        zf.write(ziel, arcname="model.onnx")
    print(json.dumps({"name": r["name"], "P_onnx": P, "P_netz": r["P"], "E_onnx": E, "E_train_jax": r["E"],
                      "score": P + E * E, "acc": 1 - E / len(y)}))


if __name__ == "__main__":
    main()

"""Structured pruning of a trained nef_train MLP: keeps the K most important neurons in every hidden layer
(importance = L2 norm of the neuron's outgoing weights), so all matrices stay dense and just get smaller.
Writes a .npz that nef_train.py can load with --init (use --breite K and the same depth/activation/w0).
Usage: python prune_neurons.py <result.json> <K> <out.npz>
"""
import json, sys
from pathlib import Path
import numpy as np

r = json.loads(Path(sys.argv[1]).read_text()); z = np.load(Path(sys.argv[1]).with_suffix(".npz"))
K = int(sys.argv[2]); n = len({k.split("_")[0] for k in z.files})
W = [z[f"{i}_W"] for i in range(n)]; b = [z[f"{i}_b"] for i in range(n)]
assert K <= W[0].shape[1]
for i in range(n - 1):  # hidden layer i: columns of W[i], rows of W[i+1]
    keep = np.sort(np.argsort(-np.linalg.norm(W[i + 1], axis=1))[:K])
    W[i], b[i], W[i + 1] = W[i][:, keep], b[i][keep], W[i + 1][keep, :]
np.savez(sys.argv[3], **{f"{i}_W": W[i] for i in range(n)}, **{f"{i}_b": b[i] for i in range(n)})
P = sum(w.size for w in W) + sum(x.size for x in b)
print(f"{r['name']}: width {r['breite']} -> {K}, parameters {r['P']:,} -> {P:,}")

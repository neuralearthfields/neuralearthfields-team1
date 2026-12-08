# Submissions (Moritz)

## slow-river – Most Efficient Overfitter

`slow-river.zip` is the exact file uploaded to the competition (contains `model.onnx`, stored).

| | |
|---|---|
| Leaderboard | E = 0, size 4.511 MB, S = 4.511 (held-out accuracy 68.79 %) |
| Model | sine MLP (SIREN-style), depth 8, width 565, 2,247,016 weights, w0 = 300, input unit vector xyz |
| Training | `run_overfit.sh A` (commit 1ddcfd7): SOAP, 90k steps, batch 65,536, lr 3e-3, ×0.93 every 1000 steps |
| Compression | `compress_onnx.py <zip> fp16k1 <out.onnx>` (commit b58f28f): weight matrices stored as float16 and cast to float32 in the graph, except the first layer (its weights are multiplied by w0 = 300 and must stay float32) |
| sha256 | 0b8139988a52267d… |

Check: `python score_notebook.py data/worldcover_train.parquet data/worldcover_test.parquet submissions/slow-river.zip`

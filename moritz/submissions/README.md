# Submissions (Moritz)

## calm-ibis – Most Efficient Overfitter (best so far)

`calm-ibis.zip` is the exact file uploaded to the competition (= `quant/onnx_mix/st2_h16.zip` on MARVIN).

| | |
|---|---|
| Leaderboard | E = 0, size 2.606 MB, S = 2.606 (held-out accuracy 68.74 %) |
| Model | same network as slow-river (run A: sine MLP depth 8, width 565, 2,247,016 weights, w0 = 300) |
| Compression | progressive quantisation with repair (`qat_train.py`, commit 02aab99): layers 8–4 frozen as int8 (one scale per output column) while layers 0–3 were fine-tuned, then layer 3, then layer 2 (each time the remaining earlier float layers repaired the new errors; Adam lr 1e-6, 1 % of each batch from points with margin < 0.5). Layer 1 stored as float16, layer 0 float32. Exported with `export_mix.py --cfg f32,h16,i8,i8,i8,i8,i8,i8,i8` (bit-packed int8 unpacked in the graph); training `run_overfit.sh A` (commit 1ddcfd7) |
| sha256 | dab4fc2348ccd9ce… |

## bright-wren – Most Efficient Overfitter

`bright-wren.zip` is the exact file uploaded to the competition (= `quant/onnx_mix/a_mix_309.zip` on MARVIN).

| | |
|---|---|
| Leaderboard | E = 0, size 3.096 MB, S = 3.096 (held-out accuracy 68.78 %) |
| Model | same network as slow-river (run A: sine MLP depth 8, width 565, 2,247,016 weights, w0 = 300) |
| Compression | post-training mixed precision per layer without retraining: int8 for layers 5 and 7, mantissa codebooks for the others, bit-packed in the ONNX graph (`mixpraez.py`, `export_mix.py`, commit 01a3ba9); training `run_overfit.sh A` (commit 1ddcfd7) |
| sha256 | 1532ec0bd3edbc6e… |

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

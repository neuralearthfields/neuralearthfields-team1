# Submissions (Moritz)

## klein-2 / klein-3 – Most Efficient Overfitter

Same chain as klein-1 but starting from kF2b_L6 (layers 1–5 int8, layer 6 int7, E = 0): margin polish of float layer 7 (hinge 0.3), L-BFGS tail with layer 7 int9 and trainable scales (E = 9), then one more L-BFGS finish on the output layer, biases and scales (hinge 0.05) → E = 0.
| | klein-2 | klein-3 |
|---|---|---|
| Export | `export_mix.py --cfg f32,i8,i8,i8,i8,i8,i7,i9,h16 --halb_bias` | same without `--halb_bias` |
| ORT check | E = 0, 1.7833 MB, min margin 0.028 | E = 0, 1.7900 MB, min margin 0.044 |
| sha256 | cec2b4b33256277d… | 3b6b6d899e79f031… |

## klein-1 – Most Efficient Overfitter (best so far)

`klein-1.zip` is the exact file uploaded to the competition (= `quant/onnx_kand/t9s_hb.zip` on MARVIN).

| | |
|---|---|
| Expected score | E = 0 (onnxruntime, all 5,504,940 points, minimum logit margin 0.123), size 1.814 MB |
| Model | sine MLP depth 8, width 498, 1,746,995 weights, w0 = 300 (base F: `run_overfit.sh`-style training, SOAP 90k, decay 0.93, base E = 2,400) |
| Compression | reverse-order progressive quantisation (`qat_rueck_torch.py`, commits ab77eb3…5329366): layers 1–6 int8 with one scale per output column, each frozen and repaired by the later float layers (Adam, then full-batch L-BFGS on a squared hinge); layer 7 int9 after a separate margin polish (hinge 0.4) and an L-BFGS-only tail stage with trainable column scales; layer 0 float32, output layer and biases float16. Export `export_mix.py --cfg f32,i8,i8,i8,i8,i8,i8,i9,h16 --halb_bias` (bit-packed, unpacked in the graph) |
| sha256 | 59195adf003fb247… |

## calm-ibis – Most Efficient Overfitter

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

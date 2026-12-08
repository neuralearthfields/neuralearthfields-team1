# Coordinate MLPs (Moritz)

JAX training code for coordinate-only land-cover networks (lon/lat → 11 WorldCover classes).

- `prepare_data.py` – builds `data/train_5km.npz` and `data/test_notebook.npz` from the official parquet files
  (copy `worldcover_train.parquet` / `worldcover_test.parquet` into `data/` first).
- `nef_train.py` – MLP training: input unit vector xyz (or spherical harmonics, `--eingang sh --L 10`, see `kugelfl.py`),
  activations sin/relu/gauss/…, optimizers Adam, SOAP and SOAP→SSBroyden2 (`pinnpipe_opt/`, adapted from PINNPipe,
  Apache-2.0, see `pinnpipe_opt/NOTICE`), optional capped loss `--verlust kappung --tau T` that saturates at T.
- `export_onnx.py` – trained weights → `model.onnx` + `submission.zip` (competition format), checks E with onnxruntime.
- `export_ensemble.py` – several trained models → one ONNX that averages their softmax probabilities.
- `run_ensemble.sh` – recipe of the 4-member ensemble (train members, export one ONNX).
- `run_overfit.sh` – recipes for the Most Efficient Overfitter (memorising sine MLPs, w0 300).
- `compress_onnx.py` – shrink a submission (fp16 except first N layers, or dynamic int8) and re-check E.
- `slim_onnx.py` – lossless renaming + float16 biases (except the first layer) on a finished submission, re-checks logits/E.
- `score_notebook.py` – scores ONNX submissions exactly like the starter notebook (P, E, P + E², test accuracy).
- `run_sin300k.sh` – recipe of the submitted sine model (depth 8, ~300k parameters, w0 60, SOAP 60k steps, τ 3).

Dependencies: jax (CUDA), optax, numpy, scipy, pyarrow, torch, onnx, onnxruntime.
Variable and argument names are partly German (Schritte = steps, Tiefe = depth, Breite = width, Verlust = loss).

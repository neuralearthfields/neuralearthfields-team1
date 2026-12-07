# Sweep: Instant-NGP with a float16 hash table

Instructions for whoever (person or coding agent) runs this sweep on a GPU
machine. Branch: `sweep-half-precision`.

## Why

The Overfitter score is **S = P + E²**, with P the size of the submitted ONNX file
**in MB** and E the misclassified training points. `half_precision.py` stores
the hash table as float16, which halves P (our best model: 27.0 MB → 13.8 MB),
but rounding can flip predictions, and a single mistake costs as much as 1 MB.
This sweep looks for the smallest model that still has E = 0 *after* rounding.

## Files

- `train_half.py`: trains exactly like `train.py` (it imports its functions),
  then rounds every weight with ≥ 100,000 values (the hash table) to float16,
  counts E again, exports the float16 ONNX file and measures its size.
  Logs `size_mb`, `train_errors` (after rounding), `train_errors_float32`,
  `efficiency_score` and `log10_efficiency_score`, the sweep target.
  Writes `outputs/sweep_half/model_<run id>.onnx` (float16, the submission
  candidate) and `..._float32.onnx`, plus `checkpoints/sweep_half_<run id>.pt`.
- `sweep_half.yaml`: the W&B sweep (Bayesian, minimises `log10_efficiency_score`).
- `half_precision.py`: converts and re-checks a finished model with onnxruntime.

## Steps

Run everything from the repository root.

1. **Branch and environment**
   ```sh
   git fetch && git checkout sweep-half-precision
   uv sync
   # tiny-cuda-nn: compile on the GPU machine, needs the CUDA compiler matching PyTorch's CUDA
   uv pip install --no-build-isolation \
     "git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch"
   uv run python -c "import tinycudann, torch; print(torch.cuda.is_available())"  # must print True
   ```

2. **Data**: `data/` is not in git. The training code expects
   `data/worldcover_train.parquet` and `data/worldcover_test.parquet`. If they are
   missing, run the first cells of `starter.ipynb`, or:
   ```sh
   mkdir -p data
   curl -L -o data/worldcover_train.parquet "https://drive.usercontent.google.com/download?id=1cJYy7f52VWs19yz3fgNGJWWvh5hzZgb_&export=download&confirm=t"
   curl -L -o data/worldcover_test.parquet  "https://drive.usercontent.google.com/download?id=1IwcpjBHjRiXJq0ennAErxP5hMbNk8wT-&export=download&confirm=t"
   head -c 4 data/worldcover_train.parquet  # must print PAR1
   ```

3. **W&B login**: `uv run wandb login`, with the team's account and server
   (the earlier `instant-ngp` sweep logged to project `neuralearthfields-team1`).

4. **Smoke test first.** `train_half.py` has not been run on a GPU yet. A short run
   must finish and print a summary dict with `size_mb` and `train_errors`:
   ```sh
   uv run python train_half.py --train_steps 500 --eval_every 100
   ```
   If it fails, fix the cause, commit the fix on this branch with a clear
   message, and repeat. Do not change the scoring (rounding rule, S = size_mb + E²).

5. **Sanity check with the known best setting** (the defaults of `train.py`):
   ```sh
   uv run python train_half.py
   ```
   Expect `size_mb` ≈ 13.8 and `train_errors_float32` = 0. Note `train_errors`
   (after rounding); this is the number the sweep tries to bring to 0 at a smaller size.

6. **The sweep**
   ```sh
   uv run wandb sweep sweep_half.yaml          # prints the sweep ID
   uv run wandb agent <entity/project/ID> --count 30
   ```
   One agent per GPU; several agents can share the same sweep ID.

7. **Check the best run with onnxruntime** (the sweep counts E with PyTorch on the
   GPU; near-tie points can differ in the real ONNX file):
   ```sh
   uv run --with onnxruntime python half_precision.py \
     --model outputs/sweep_half/model_<run id>_float32.onnx
   ```
   This writes `outputs/model.onnx` and `outputs/submission.zip` and prints P, E, S.
   Do not upload the submission; leave that to the team.

## Report back

- Sweep ID / URL, and the number of runs finished.
- Top 5 runs by `efficiency_score`: run id, their sweep parameters,
  `size_mb`, `train_errors`, `train_errors_float32`, `test_accuracy`.
- The `half_precision.py` output for the best run.
- Copy the best run's ONNX files and checkpoint somewhere durable;
  `outputs/` and `checkpoints/` are not in git.

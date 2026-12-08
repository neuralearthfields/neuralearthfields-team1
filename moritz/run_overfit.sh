#!/bin/bash
# Most Efficient Overfitter: sine MLP (SIREN-style first layer, w0 300), depth 8, memorising all 5.5M training points.
# Score S = size_MB + E^2, so the goal is E = 0 first; the file is ~4 bytes per parameter.
#   ./run_overfit.sh A|B|C     (one GPU each, ~1.5-2.5 h on an A40)
set -e
PY=${PY:-python}
C="--opt soap --act sin --tiefe 8 --w0 300 --daten data --aus results"
case "$1" in
  A) $PY nef_train.py $C --budget 2250000 --schritte 90000 --decay_rate 0.93 --name of_sin_2250k_w300_90k_d093 ;;
  B) $PY nef_train.py $C --budget 2500000 --schritte 90000 --decay_rate 0.93 --name of_sin_2500k_w300_90k_d093 ;;
  C) $PY nef_train.py $C --budget 2250000 --schritte 60000 --seed 1 --name of_sin_2250k_w300_60k_s1 ;;
esac
# Smaller networks for a smaller file (fp16 except first layer afterwards, see compress_onnx.py):
#   ./run_overfit.sh D|E          from scratch, 2.0M / 1.8M parameters
#   ./run_overfit.sh P <K>        prune run A to width K per hidden layer and fine-tune
case "$1" in
  D) $PY nef_train.py $C --budget 2000000 --schritte 90000 --decay_rate 0.93 --name of_sin_2000k_w300_90k_d093 ;;
  E) $PY nef_train.py $C --budget 1800000 --schritte 90000 --decay_rate 0.93 --name of_sin_1800k_w300_90k_d093 ;;
  F) $PY nef_train.py $C --budget 1750000 --schritte 90000 --decay_rate 0.93 --name of_sin_1750k_w300_90k_d093 ;;
  G) $PY nef_train.py $C --budget 1600000 --schritte 90000 --decay_rate 0.93 --name of_sin_1600k_w300_90k_d093 ;;
  P) $PY prune_neurons.py results/of_sin_2250k_w300_90k_d093.json $2 results/pruned_A_k$2.npz
     $PY nef_train.py $C --breite $2 --init results/pruned_A_k$2.npz --lr 1e-3 --warmup 500 --schritte 40000 \
         --decay_rate 0.92 --name of_pruned_A_k$2 ;;
esac

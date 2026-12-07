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

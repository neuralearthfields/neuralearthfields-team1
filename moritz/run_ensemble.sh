#!/bin/bash
# Recipe of the 4-member ensemble (submission "still-heron"): trains the members and exports one ONNX.
# Members: ReLU d8 3M (cross-entropy), ReLU d8 3M (capped loss tau 2), sine d8 300k (w0 60, tau 3), sine d8 100k (w0 60, tau 2).
# All: SOAP, 60k steps, batch 65536, lr 3e-3 (warmup 2000, x0.9 every 1000 steps), seed 0.
# Train the members in parallel (one GPU each), then run the export step:
#   ./run_ensemble.sh member <1-4>      # on a GPU node
#   ./run_ensemble.sh export            # on any node (CPU is enough)
set -e
PY=${PY:-python}
C="--opt soap --tiefe 8 --schritte 60000 --daten data --aus results"
case "$1" in
  member)
    case "$2" in
      1) $PY nef_train.py $C --act relu --budget 3000000 --name ens_relu_3m_ce ;;
      2) $PY nef_train.py $C --act relu --budget 3000000 --verlust kappung --tau 2 --name ens_relu_3m_tau2 ;;
      3) $PY nef_train.py $C --act sin --w0 60 --budget 300000 --verlust kappung --tau 3 --name ens_sin_300k_tau3 ;;
      4) $PY nef_train.py $C --act sin --w0 60 --budget 100000 --verlust kappung --tau 2 --name ens_sin_100k_tau2 ;;
    esac ;;
  export)
    $PY export_ensemble.py results/ensemble4.onnx results/ens_relu_3m_ce.json results/ens_relu_3m_tau2.json \
        results/ens_sin_300k_tau3.json results/ens_sin_100k_tau2.json
    $PY score_notebook.py data/worldcover_train.parquet data/worldcover_test.parquet results/ensemble4.zip ;;
esac

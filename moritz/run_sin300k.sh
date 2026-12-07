#!/bin/bash
# Sine MLP, depth 8, ~300k parameters, w0 60, SOAP 60k steps, capped loss (tau 3); export to ONNX and score.
# Run from this folder on a GPU node, e.g.
#   sbatch --account=ag_ilr_russwurm --partition=mlgpu_medium --reservation=hackathon_team1 --gres=gpu:1 \
#          --cpus-per-task=16 --mem=64G --time=01:00:00 run_sin300k.sh
set -e
PY=${PY:-python}
NAME=sin_d8_b300000_tau3
$PY nef_train.py --opt soap --act sin --tiefe 8 --budget 300000 --w0 60 --schritte 60000 \
    --verlust kappung --tau 3 --daten data --aus results --name $NAME
$PY export_onnx.py results/$NAME.json results/$NAME.onnx
$PY score_notebook.py data/worldcover_train.parquet data/worldcover_test.parquet results/$NAME.zip

#!/bin/bash
#SBATCH --job-name=w160_int8
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=150G
#SBATCH --time=00:50:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_int8_%j.log
# Test: Ensemble g1 + g3 + genau als int8 exportieren (Vergleich: fp16-Ensemble ens3 = offiziell 82,30, 1 km 83,93)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
../venv/bin/python w160/export_experten.py w160/onnx/ens3_int8 w160/stand/ens3_g1 w160/stand/ens3_g3 w160/stand/genau --int8 2>&1 | grep -v -i warn

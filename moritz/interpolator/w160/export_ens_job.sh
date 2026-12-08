#!/bin/bash
#SBATCH --job-name=w160_exens
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=00:50:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_exens_%j.log
# Aufruf: sbatch w160/export_ens_job.sh <zielname> <stamm1> <stamm2> ...  (int8-Ensemble, prüft ONNX, sha256)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1; Z=$1; shift
../venv/bin/python w160/export_experten.py w160/onnx/$Z "$@" 2>&1 | grep -v -i warn
sha256sum w160/onnx/$Z.zip

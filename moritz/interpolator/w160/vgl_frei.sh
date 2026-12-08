#!/bin/bash
#SBATCH --job-name=w160_vgl
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --time=00:40:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_vgl_%j.log
# Aufruf: sbatch w160/vgl_frei.sh --a <stämme> --b <stämme>   (Suffix :i8 = int8 wie im Export)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
../venv/bin/python w160/vergleich.py "$@" 2>&1 | grep -v -i warn

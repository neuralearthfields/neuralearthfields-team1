#!/bin/bash
#SBATCH --job-name=w160_enstest
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --time=00:55:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_enstest_%j.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
../venv/bin/python w160/ens_test.py 2>&1 | grep -v -i warn

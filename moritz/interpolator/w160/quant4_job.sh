#!/bin/bash
#SBATCH --job-name=w160_q4
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=00:40:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_q4_%j.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
../venv/bin/python w160/quant_test4.py "$@" 2>&1 | grep -v -i warn

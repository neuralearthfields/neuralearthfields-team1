#!/bin/bash
#SBATCH --job-name=w160_quant
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=100G
#SBATCH --time=00:40:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_quant_%j.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
../venv/bin/python w160/quant_test.py w160/stand/${1:-genau} 2>&1 | grep -v -i warn

#!/bin/bash
#SBATCH --job-name=w160_schwer
#SBATCH --partition=intelsr_devel,intelsr_short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_schwer_%j.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1; export PATH=$HOME/.local/bin:$PATH
uv run --offline python w160/schwer_auswahl.py ${1:-0.3} 2>&1 | grep -v -i warn

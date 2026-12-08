#!/bin/bash
#SBATCH --job-name=w160_zusf
#SBATCH --partition=intelsr_short,vlm_short,lm_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_zus_%j.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PATH=$HOME/.local/bin:$PATH; export PYTHONUNBUFFERED=1
uv run --offline python w160/zusammen.py ${1:-} 2>&1 | grep --line-buffered -v -i warn

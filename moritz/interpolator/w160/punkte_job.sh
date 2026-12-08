#!/bin/bash
#SBATCH --job-name=w160_punkte
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-31
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_punkte_%A_%a.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PATH=$HOME/.local/bin:$PATH; export PYTHONUNBUFFERED=1
uv run --offline python w160/punkte.py $SLURM_ARRAY_TASK_ID 32 2>&1 | grep --line-buffered -v -i warn

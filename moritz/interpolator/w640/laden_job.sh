#!/bin/bash
#SBATCH --job-name=w640_laden
#SBATCH --partition=intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-15
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w640_laden_%A_%a.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PATH=$HOME/.local/bin:$PATH; export PYTHONUNBUFFERED=1
uv run --offline python w640/laden.py $SLURM_ARRAY_TASK_ID 16 2>&1 | grep --line-buffered -v -i warn

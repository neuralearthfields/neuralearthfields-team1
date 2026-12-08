#!/bin/bash
#SBATCH --job-name=w160_labels
#SBATCH --partition=intelsr_short,vlm_short,lm_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-47
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_labels_%A_%a.log
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PATH=$HOME/.local/bin:$PATH; export PYTHONUNBUFFERED=1
uv run --offline python w160/labels.py $SLURM_ARRAY_TASK_ID 48 2>&1 | grep --line-buffered -v -i warn

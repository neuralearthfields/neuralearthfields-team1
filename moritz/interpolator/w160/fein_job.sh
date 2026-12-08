#!/bin/bash
#SBATCH --job-name=w160_fein
#SBATCH --partition=intelsr_short,lm_short,vlm_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=0-31
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_fein_%A_%a.log
# Aufruf: sbatch w160/fein_job.sh <Faktor>   (8 = 80 m, 4 = 40 m): Vektoren an den Trainingspunkten; Aufgabe 0 lädt zusätzlich die Testpunkte
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PATH=$HOME/.local/bin:$PATH; export PYTHONUNBUFFERED=1
[ "$SLURM_ARRAY_TASK_ID" = "0" ] && uv run --offline python w160/test_vek.py $1 2>&1 | grep --line-buffered -v -i warn
uv run --offline python w160/punkte.py $SLURM_ARRAY_TASK_ID 32 $1 2>&1 | grep --line-buffered -v -i warn

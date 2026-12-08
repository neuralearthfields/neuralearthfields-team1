#!/bin/bash
#SBATCH --job-name=w160_fein4
#SBATCH --partition=intelsr_short,lm_short,vlm_short
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --array=0-95
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_fein4_%A_%a.log
# 40-m-AEF-Vektoren (Übersicht Faktor 4) an den Trainingspunkten, 96 Teile; Aufgabe 0 zusätzlich an den offiziellen Testpunkten
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PATH=$HOME/.local/bin:$PATH; export PYTHONUNBUFFERED=1
sleep $((SLURM_ARRAY_TASK_ID % 30))
[ "$SLURM_ARRAY_TASK_ID" = "0" ] && uv run --offline python w160/test_vek.py 4 2>&1 | grep --line-buffered -v -i warn
uv run --offline python w160/punkte.py $SLURM_ARRAY_TASK_ID 96 4 2>&1 | grep --line-buffered -v -i warn
ls w160/punkte_f4_$(printf %02d $SLURM_ARRAY_TASK_ID).npz || exit 1

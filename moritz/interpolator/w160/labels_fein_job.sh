#!/bin/bash
#SBATCH --job-name=w160_labf
#SBATCH --partition=intelsr_short,lm_short,vlm_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-95
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_labf_%A_%a.log
# Aufruf: sbatch w160/labels_fein_job.sh <Faktor>   (8 = 80 m): Lehrer w160/lehrer_f<F>_gross.pt auf dem 153-m-Raster, Fenster-Mittel
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
sleep $((SLURM_ARRAY_TASK_ID % 20))  # Start entzerren (uv-Cache)
../venv/bin/python -c "import rasterio, pyproj, neuralftw" 2>/dev/null && PY=../venv/bin/python || { export PATH=$HOME/.local/bin:$PATH; PY="uv run --offline python"; }
$PY w160/labels.py $SLURM_ARRAY_TASK_ID 96 $1 2>&1 | grep --line-buffered -v -i warn

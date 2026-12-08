#!/bin/bash
#SBATCH --job-name=nef_gitter
#SBATCH --partition=mlgpu_medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=07:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_gitter_%j.log
# Aufruf: sbatch w160/gitter_job.sh <Argumente für gitter.py>
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
../venv/bin/python w160/gitter.py "$@"

#!/bin/bash
#SBATCH --job-name=nef_w640
#SBATCH --partition=mlgpu_medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=07:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w640_schueler_%j.log
# Aufruf: sbatch schueler_job.sh <Argumente für schueler.py>
cd /lustre/mlnvme/data/mlucas_ext-nef
venv/bin/python emb/w640/schueler.py "$@"

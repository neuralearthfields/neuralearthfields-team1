#!/bin/bash
#SBATCH --job-name=nef_experten
#SBATCH --partition=mlgpu_short,mlgpu_medium,sgpu_short,sgpu_medium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=05:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_experten_%j.log
# Aufruf (aus emb/): sbatch w160/experten_job.sh --grenzen -180 27.6 180 --log2T 26 --stunden 3.75 --name x2
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
../venv/bin/python w160/experten.py "$@"

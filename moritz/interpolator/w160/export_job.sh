#!/bin/bash
#SBATCH --job-name=w160_export
#SBATCH --partition=intelsr_devel
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_export_%j.log
# Aufruf: sbatch w160/export_job.sh <modellname> <zielname>   (Stand wird vorher kopiert, damit das Training weiterschreiben kann)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
mkdir -p w160/stand; cp w160/modelle/$1.pt w160/stand/$2.pt; cp w160/modelle/$1.json w160/stand/$2.json
grep -o '"schritt": [0-9]*' w160/stand/$2.json | tail -1
../venv/bin/python w160/export.py w160/stand/$2 w160/onnx/$2.onnx 2>&1 | grep -v -i warn

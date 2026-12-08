#!/bin/bash
#SBATCH --job-name=w160_ens
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_ens_%j.log
# Ensemble (Summe der Logits) aus g1 jetzt, g2 (Schritt 5000), g3 Schritt 9000 (genau) und g3 jetzt; externe Gewichte (> 2 GB)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
cp w160/modelle/g1.pt w160/stand/ens_g1.pt; cp w160/modelle/g1.json w160/stand/ens_g1.json
cp w160/modelle/g3.pt w160/stand/ens_g3.pt; cp w160/modelle/g3.json w160/stand/ens_g3.json
for s in ens_g1 g2_s5000 genau ens_g3; do echo $s $(grep -o '"schritt": [0-9]*' w160/stand/$s.json | tail -1); done
../venv/bin/python w160/export_experten.py w160/onnx/ens4 w160/stand/ens_g1 w160/stand/g2_s5000 w160/stand/genau w160/stand/ens_g3 2>&1 | grep -v -i warn

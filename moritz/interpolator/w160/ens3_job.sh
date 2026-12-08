#!/bin/bash
#SBATCH --job-name=w160_ens3
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_ens3_%j.log
# Ensemble unter der Upload-Grenze von 4 GiB: g1 jetzt + g3 jetzt + g3 Schritt 9000 (genau)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
cp w160/modelle/g1.pt w160/stand/ens3_g1.pt; cp w160/modelle/g1.json w160/stand/ens3_g1.json
cp w160/modelle/g3.pt w160/stand/ens3_g3.pt; cp w160/modelle/g3.json w160/stand/ens3_g3.json
for s in ens3_g1 ens3_g3 genau; do echo $s $(grep -o '"schritt": [0-9]*' w160/stand/$s.json | tail -1); done
../venv/bin/python w160/export_experten.py w160/onnx/ens3 w160/stand/ens3_g1 w160/stand/ens3_g3 w160/stand/genau 2>&1 | grep -v -i warn
sha256sum w160/onnx/ens3.zip

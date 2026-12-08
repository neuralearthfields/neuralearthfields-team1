#!/bin/bash
#SBATCH --job-name=w160_genau
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_genau_%j.log
# Stand von g3 sichern, als einzelne ONNX (genau) und als 4x-Experten mit externen Gewichten (6-GB-Uploadtest) exportieren
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1
mkdir -p w160/stand; cp w160/modelle/g3.pt w160/stand/genau.pt; cp w160/modelle/g3.json w160/stand/genau.json
grep -o '"schritt": [0-9]*' w160/stand/genau.json | tail -1
../venv/bin/python w160/export.py w160/stand/genau w160/onnx/genau.onnx 2>&1 | grep -v -i warn
../venv/bin/python w160/export_experten.py w160/onnx/genau_x4 w160/stand/genau w160/stand/genau w160/stand/genau w160/stand/genau 2>&1 | grep -v -i warn

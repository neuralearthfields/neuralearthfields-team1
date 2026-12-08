#!/bin/bash
#SBATCH --job-name=w160_vgl
#SBATCH --partition=lm_short,intelsr_short
#SBATCH --cpus-per-task=48
#SBATCH --mem=150G
#SBATCH --time=00:40:00
#SBATCH --output=/lustre/mlnvme/data/mlucas_ext-nef/emb/logs/w160_vgl_%j.log
# Aufruf: sbatch w160/vergleich_job.sh <tag>  — vergleicht den aktuellen Stand (x2 + g3 + g1, als stand/<tag>_*) mit genau-2 (ens3)
cd /lustre/mlnvme/data/mlucas_ext-nef/emb; export PYTHONUNBUFFERED=1; T=${1:-z1}
for s in x2_e0 x2_e1 g3 g1 g4; do [ -f w160/modelle/$s.pt ] && cp w160/modelle/$s.pt w160/stand/${T}_$s.pt && cp w160/modelle/$s.json w160/stand/${T}_$s.json; done
for s in x2_e0 g3 g1 g4; do echo $s $(grep -o '"schritt": [0-9]*' w160/stand/${T}_$s.json | tail -1); done
../venv/bin/python w160/vergleich.py --a w160/stand/${T}_x2_e0 w160/stand/${T}_x2_e1 w160/stand/${T}_g3 w160/stand/${T}_g1 --b w160/stand/ens3_g1 w160/stand/ens3_g3 w160/stand/genau 2>&1 | grep -v -i warn

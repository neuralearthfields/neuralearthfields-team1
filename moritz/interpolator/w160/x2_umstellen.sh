#!/bin/bash
# x2 (Overlap-Schritt im g3-Job 29553581) auf die 80-m-Labels umstellen: Stand sichern, Schritt beenden, Warmstart mit --labels _f8.
# Auf marvin aus emb/ ausführen. g3 (Batch-Schritt) läuft weiter.
cd /lustre/mlnvme/data/mlucas_ext-nef/emb
[ -f w160/labels_f8.npy ] && [ -f w160/labels_f8_key.npy ] || { echo "Labels _f8 fehlen noch"; exit 1; }
for e in e0 e1; do cp w160/modelle/x2_$e.pt w160/stand/x2alt_$e.pt; cp w160/modelle/x2_$e.json w160/stand/x2alt_$e.json; done
echo "Stand gesichert: $(grep -o '"schritt": [0-9]*' w160/stand/x2alt_e0.json | tail -1)"
S=$(squeue -s -j 29553581 -h -o "%i %j" | grep python | awk '{print $1}' | head -1)
echo "x2-Schritt: $S"; squeue -s -j 29553581 -h -o "%i %j %M"
[ -n "$S" ] && scancel $S; sleep 20
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
setsid nohup srun --jobid=29553581 --overlap -n1 --cpus-per-task=4 ../venv/bin/python w160/experten.py --grenzen -180 27.6 180 --log2T 26 --stunden 4 --ende 07:30 --labels _f8 --init w160/stand/x2alt_e0 w160/stand/x2alt_e1 --seed 12 --name x2_8 > logs/w160_x2_8.log 2>&1 < /dev/null &
sleep 90; grep -v -i warn logs/w160_x2_8.log | tail -n 6 | cut -c1-200; squeue -s -j 29553581 -h -o "%i %j %M"

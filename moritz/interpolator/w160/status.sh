#!/bin/bash
# Stand aller Läufe (auf marvin aus emb/ ausführen): Prozesse, letzte Berichte, Fehler
cd /lustre/mlnvme/data/mlucas_ext-nef/emb
echo "== Jobs"; squeue -u mlucas_ext -h -o "%i %j %T %M %N" | grep -E "nef_gitter|nef_experten|w160" 
for f in w160_experten_in_g3.log:x2 w160_gitter_29553581.log:g3 w160_g4_in_g1.log:g4 w160_gitter_29552963.log:g1; do
  log=logs/${f%%:*}; n=${f##*:}; echo "== $n ($(stat -c %y $log 2>/dev/null | cut -c12-19))"
  grep "schritt" $log 2>/dev/null | tail -n 2 | cut -c1-200
  grep -i -E "Traceback|Error|out of memory|Killed|CANCELLED|srun: error" $log 2>/dev/null | tail -n 3 | cut -c1-200
done
echo "== GPU"; for j in 29553581 29552963; do srun --jobid=$j --overlap -n1 nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1 | head -1; done
echo "== Prozesse auf dem Login (srun-Clients)"; pgrep -u mlucas_ext -af "srun --jobid" | cut -c1-140
date

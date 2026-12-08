#!/bin/bash
# Fortsetzung eines Experten-Laufs in derselben Slurm-Zuteilung (Warmstart, neues Ende), danach alten Prozess anhalten (SIGSTOP),
# damit der Job (und die GPU) bis zum Zeitlimit bestehen bleibt. Auf marvin aus emb/ ausführen.
# Aufruf: bash w160/fortsetzung.sh <JOB> <ALTER_NAME> <NEUER_NAME> <ENDE HH:MM> <LOG2T> <GRENZEN...>
set -u; cd /lustre/mlnvme/data/mlucas_ext-nef/emb
J=$1; ALT=$2; NEU=$3; ENDE=$4; L2=$5; shift 5; GR="$*"; NE=$(( $# - 1 ))
INIT=""; for k in $(seq 0 $((NE - 1))); do cp w160/modelle/${ALT}_e$k.pt w160/stand/${ALT}c_e$k.pt; cp w160/modelle/${ALT}_e$k.json w160/stand/${ALT}c_e$k.json; INIT="$INIT w160/stand/${ALT}c_e$k"; done
echo "Warmstart von $ALT $(grep -o '"schritt": [0-9]*' w160/stand/${ALT}c_e0.json | tail -1)"
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
setsid nohup srun --jobid=$J --overlap -n1 --cpus-per-task=4 ../venv/bin/python w160/experten.py --grenzen $GR --log2T $L2 --stunden 4 --ende $ENDE --labels _f8 --init $INIT --lr ${LR:-5.8e-3} --lr_mlp ${LRM:-1.16e-3} ${EXTRA:-} --seed $((RANDOM % 1000)) --name $NEU > logs/w160_$NEU.log 2>&1 < /dev/null &
for i in $(seq 1 30); do grep -q "Runde 20\|Traceback\|out of memory" logs/w160_$NEU.log 2>/dev/null && break; sleep 5; done
grep -v -i warn logs/w160_$NEU.log | tail -n 3 | cut -c1-160
if grep -q "Runde 20" logs/w160_$NEU.log; then
  for i in $(seq 1 180); do grep -q "schritt.: 1000" logs/w160_$NEU.log && break; sleep 10; done; echo "erster Stand der Fortsetzung: $(grep schritt logs/w160_$NEU.log | head -n 1 | cut -c1-120)"
  srun --jobid=$J --overlap -n1 bash -c "pgrep -f '^\.\./venv/bin/python w160/(experten|gitter)\.py .*--name $ALT\$' | xargs -r kill -STOP; sleep 1; ps -o pid,stat,args -p \$(pgrep -d, -f '^\.\./venv/bin/python w160/' ) | cut -c1-120"
else echo "Fortsetzung läuft NICHT – alter Prozess bleibt aktiv"; fi

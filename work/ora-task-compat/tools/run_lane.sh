#!/bin/bash
# One sequential lane of formal runs with an admission override. Usage: run_lane.sh <name> <vram_gib> <reason> ; jobs from _ops/<name>.queue.txt ("<task> <seed> flags")
cd "$(dirname "$0")/../../.." || exit 1
OPS=.isaac-test-data/work/ora-task-compat/_ops; NAME=$1; GIB=$2; REASON=$3; LOG=$OPS/$NAME.log.txt
echo "$(date +%FT%T) RUNNER start lane=$NAME vram_gib_override=$GIB" >> $LOG
while read -r task seed flags; do
  [ -z "$task" ] && continue; [ -f $OPS/$NAME.STOP ] && { echo "$(date +%FT%T) STOPPED" >> $LOG; exit 0; }
  t0=$(date +%s); echo "$(date +%FT%T) START $task $seed $flags" >> $LOG
  out=$(ora-runtime/robodojo-runtime/env/bin/python -B work/ora-task-compat/tools/launch_with_vram_override.py "$GIB" "$REASON" -- --mode formal --task "$task" --layout-id "$seed" --parallel --waive-admission $flags 2>&1 | grep -E "^(RUN|EXIT|REFUSED)" | tr '\n' ' ')
  echo "$(date +%FT%T) DONE $task $seed $flags lived_s=$(( $(date +%s) - t0 )) :: $out" >> $LOG
done < $OPS/$NAME.queue.txt
echo "$(date +%FT%T) IDLE queue finished" >> $LOG

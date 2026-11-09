#!/bin/bash
set -u
cd /srv/zrh
L=work/ora-task-compat/match_and_pick_from_conveyor/launch_formal.py
OUT=/tmp/zrh-archive/scratchpad/conveyor-runs.txt
: > $OUT
run() { local log; log=$(python3 -B $L "$@" 2>&1); local rc=$?; local r; r=$(echo "$log" | awk '/^RUN /{print $2}' | tail -1); echo "$* rc=$rc run=$r" >> $OUT; echo "$log" | tail -3 | cut -c1-400 >> $OUT; echo "$r"; return $rc; }
Q=$(run --mode qualification) || exit 1
V=$(run --mode services) || exit 2
K=$(run --mode mechanism --layout-id 37) || exit 3
S=$(run --mode smoke --layout-id 37 --qualification $Q/qualification.json) || exit 4
for SEED in 32 6; do run --mode formal --layout-id $SEED --qualification $Q/qualification.json --mechanism $K/mechanism-report.json >/dev/null; done
echo ALL_DONE >> $OUT

#!/bin/bash
# Batch 2 (2026-11-04): each task's two seeds in parallel; tasks one after another.
cd /srv/zrh
OUT=/tmp/zrh-archive/scratchpad/batch2-runs.txt
L=work/ora-task-compat/robodojo_generic/launch_formal.py
PY=ora-runtime/robodojo-runtime/env/bin/python
one() { log=$($PY -B $L --mode formal --task $1 --layout-id $2 --parallel --waive-admission 2>&1); echo "$1 seed $2 rc=$? $(echo "$log" | grep -E '^RUN|^EXIT' | tr '\n' ' ')" >> $OUT; echo "$log" | grep -v "^RUN\|^EXIT\|WAIT_GPU" | tail -3 | cut -c1-300 >> $OUT; }
for pair in "arrange_largest_number 1 29" "play_tic_tac_toe 23 72" "press_by_number 63 19" "deposit_coin 22 33" "plug_in_charger 38 41" "insert_tubes 47 40" "push_T 36 9" "play_Xylophone 10 11" "sweep_blocks 27 40" "store_laptop_and_headphones 36 2" "make_toast 15 20" "organize_table 45 15"; do
  [ -f /tmp/zrh-archive/scratchpad/batch2.STOP ] && { echo STOPPED >> $OUT; exit 0; }
  set -- $pair; echo "START $1 $(date -Iseconds)" >> $OUT; one $1 $2 & one $1 $3 & wait; echo "DONE $1 $(date -Iseconds)" >> $OUT
done
echo ALL_DONE >> $OUT

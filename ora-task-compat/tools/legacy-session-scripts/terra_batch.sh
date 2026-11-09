#!/bin/bash
# gpt-6.1-terra repeat: each task's two seeds in parallel; tasks one after another.
cd /srv/zrh
OUT=/tmp/zrh-archive/scratchpad/terra-runs.txt
: > $OUT
L=work/ora-task-compat/robodojo_generic/launch_formal.py
PY=ora-runtime/robodojo-runtime/env/bin/python
one() { log=$($PY -B $L --mode formal --task $1 --layout-id $2 --parallel --waive-admission --model gpt-6.1-terra 2>&1); echo "$1 seed $2 rc=$? $(echo "$log" | grep -E '^RUN|^EXIT' | tr '\n' ' ')" >> $OUT; echo "$log" | grep -v "^RUN\|^EXIT" | tail -3 | cut -c1-300 >> $OUT; }
for pair in "hang_mugs 13 10" "insert_key 1 39"; do
  set -- $pair; one $1 $2 & one $1 $3 & wait
done
echo ALL_DONE >> $OUT

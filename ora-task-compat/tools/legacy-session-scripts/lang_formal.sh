#!/bin/bash
cd /srv/zrh
S=/tmp/zrh-archive/scratchpad
A=.isaac-test-data/work/ora-task-compat/stack_blocks_by_language/seed-selection-166f7913/authorization.json
: > $S/lang-formal-runs.txt
for SEED in 18 29; do
  log=$(PYTHONPATH=work/ora-task-compat/stack_blocks_by_language:work/ora-b601-pickup:ORA:work ora-runtime/robodojo-runtime/env/bin/python -B $S/lang_formal_waived.py $A $SEED 2>&1); rc=$?
  echo "seed $SEED rc=$rc $(echo "$log" | grep -E '^RUN|^FINISHED' | tr '\n' ' ')" >> $S/lang-formal-runs.txt
  echo "$log" | tail -4 >> $S/lang-formal-runs.txt
done
echo ALL_DONE >> $S/lang-formal-runs.txt

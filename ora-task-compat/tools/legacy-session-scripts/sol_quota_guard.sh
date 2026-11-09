#!/bin/bash
# Emits queue events; on a finished run whose CLI events show a usage/rate limit, counts it; 2 consecutive -> STOP queue.
S=/tmp/zrh-archive/scratchpad
L=$S/queue-sol-log.txt; touch $L; P=$S/sol-guard-pos; lines=$(cat $P 2>/dev/null || wc -l < $L); consec=0
while true; do
  n=$(wc -l < $L)
  if [ $n -gt $lines ]; then
    sed -n "$((lines+1)),${n}p" $L | while read -r line; do
      echo "$line" | sed -E 's/ --reach-map.*sol//; s#run=/.*/generic/#run=#'
    done
    for run in $(sed -n "$((lines+1)),${n}p" $L | grep -o 'run=[^ ]*' | cut -d= -f2); do
      hit=$(cat $run/public/history/native-*-cli-events.jsonl $run/worker.log 2>/dev/null | grep -aoiE 'usage[_ ]limit[a-z_ ]*|rate[_ ]limit[a-z_]*_reached|insufficient[_ ]quota|status[^0-9]{0,6}429|quota exceeded|credits? (exhausted|required)' | head -1)
      if [ -n "$hit" ]; then
        c=$(cat $S/sol-quota-consec 2>/dev/null || echo 0); c=$((c+1)); echo $c > $S/sol-quota-consec
        echo "ALERT quota/limit signal in $run: $hit (consecutive $c)"
        if [ $c -ge 2 ]; then touch $S/queue-sol.STOP; echo "ALERT queue STOPPED after $c consecutive limit failures"; fi
      else
        grep -q "rc=0 run=$run" <(sed -n "1,${n}p" $L) && echo 0 > $S/sol-quota-consec
      fi
    done
    lines=$n; echo $n > $P
  fi
  for r in $(ps -eo args | grep -o "generic/[a-zA-Z_]*/formal-[0-9a-f]*" | sort -u); do
    d=/srv/zrh/.isaac-test-data/work/ora-task-compat/$r
    h=$(cat $d/public/history/native-*-cli-events.jsonl 2>/dev/null | grep -aoiE 'usage[_ ]limit[a-z_ ]*|insufficient[_ ]quota|quota exceeded' | head -1)
    [ -n "$h" ] && [ ! -f $d/.quota-alerted ] && touch $d/.quota-alerted && echo "ALERT live run $r sees limit signal: $h"
  done
  sleep 30
done

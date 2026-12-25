#!/bin/bash
# Post-run pipeline (v0.3): for every finished generic run not yet finalized:
#   review videos -> verify -> delete motion frames (user-authorized 2026-11-05) -> replay page -> storage finalize -> retention tier.
# Usage: finalize_runs.sh [--once] [--since 'YYYY-MM-DD HH:MM'] [--tier keep|lean]
# Log: _ops/finalize.log   Stop a loop: touch _ops/finalize.STOP
cd "$(dirname "$0")/../../.." || exit 1
ROOT=$PWD; PY=ora-runtime/robodojo-runtime/env/bin/python; T=work/ora-task-compat/tools
G=$ROOT/.isaac-test-data/work/ora-task-compat/generic; OPS=$ROOT/.isaac-test-data/work/ora-task-compat/_ops
mountpoint -q $ROOT/.isaac-test-data || { echo "data container not mounted"; exit 1; }
mkdir -p $OPS; LOG=$OPS/finalize.log; ONCE=0; SINCE='2026-11-09 00:00'; TIER=keep
while [ $# -gt 0 ]; do case $1 in --once) ONCE=1;; --since) SINCE=$2; shift;; --tier) TIER=$2; shift;; esac; shift; done
while [ ! -f $OPS/finalize.STOP ]; do
  for r in $(find $G -maxdepth 2 -name 'formal-*' -type d -newermt "$SINCE"); do
    [ -f $r/.storage-finalized ] && continue
    grep -q '"exited"' $r/launch-status.json 2>/dev/null || continue
    if [ ! -f $r/review-video/video-report.json ] && [ -f $r/motion-timeline.jsonl ]; then
      nice -n 10 $PY $T/render_review_video.py $r >> $LOG 2>&1
      [ -d $r/review-video/frames ] && [ -f $r/review-video/video-report.json ] && $PY -c "import shutil,sys;shutil.rmtree(sys.argv[1])" $r/review-video/frames
    fi
    $PY $T/delete_motion_frames.py $r >> $LOG 2>&1
    [ -f $T/run_replay.py ] && [ -f $r/review-video/video-report.json ] && $PY $T/run_replay.py $r >> $LOG 2>&1
    rel=${r#$ROOT/}
    if nice -n 10 $PY work/storage_maintenance.py finalize-run "$rel" >> $LOG 2>&1; then
      [ "$TIER" = lean ] && [ -f $T/slim_run.py ] && $PY $T/slim_run.py --tier lean --apply $r >> $LOG 2>&1
      touch $r/.storage-finalized; echo "$(date -Iseconds) finalized $r" >> $LOG
    else echo "$(date -Iseconds) FAILED $r" >> $LOG; fi
  done
  [ $ONCE = 1 ] && break
  sleep 300
done

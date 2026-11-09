#!/bin/bash
# Every 5 min: for finished generic runs since 11-03, render review video if missing, then storage finalize-run once.
cd /srv/zrh
PY=ora-runtime/robodojo-runtime/env/bin/python
S=/tmp/zrh-archive/scratchpad
G=$PWD/.isaac-test-data/work/ora-task-compat/generic
LOG=$S/finalize-loop.log
while [ ! -f $S/finalize-loop.STOP ]; do
  for r in $(find $G -maxdepth 2 -name 'formal-*' -type d -newermt '2026-11-03 09:00'); do
    [ -f $r/.storage-finalized ] && continue
    grep -q exited $r/launch-status.json 2>/dev/null || continue
    [ -f $r/token-usage.json ] || continue
    if [ ! -f $r/review-video/video-report.json ] && [ -f $r/motion-timeline.jsonl ]; then
      nice -n 10 $PY $S/codex_video.py $r >> $LOG 2>&1
      [ -d $r/review-video/frames ] && [ -f $r/review-video/video-report.json ] && $PY -c "import shutil,sys;shutil.rmtree(sys.argv[1])" $r/review-video/frames
    fi
    $PY $S/delete_motion_frames.py $r >> $LOG 2>&1
    rel=${r#$PWD/}
    if nice -n 10 $PY work/storage_maintenance.py finalize-run "$rel" >> $LOG 2>&1; then touch $r/.storage-finalized; echo "$(date -Iseconds) finalized $r" >> $LOG; else echo "$(date -Iseconds) FAILED $r" >> $LOG; fi
  done
  sleep 300
done

"""Wall-budget credits (harness v0.3).

The 3600 s rule limits the policy's own time. Waits caused by the host or the
provider (model-at-capacity back-off, attempts voided by the CLI memory guard,
a failed CLI start that is retried, queueing for the shared model-load lock,
waiting for free GPU memory) are logged here and subtracted from the elapsed
time used for the "no new call after 3600 s" decision. Both the raw and the
credited elapsed time are reported in the trial report.
"""
import json
import threading
import time

_lock = threading.Lock()
_run = None
_total = 0.0
MAX_TOTAL_CREDIT_S = 3600.0   # raw wall time can therefore never exceed 2 x the budget


def bind(run):
    global _run, _total
    _run = run; _total = 0.0


def credit(seconds, reason, **extra):
    global _total
    seconds = float(seconds)
    if seconds <= 0: return
    with _lock:
        granted = max(0.0, min(seconds, MAX_TOTAL_CREDIT_S - _total)); _total += granted
        if _run is not None:
            with (_run/'budget-credits.jsonl').open('a') as f:
                f.write(json.dumps({'at': time.time(), 'seconds': round(seconds, 2), 'granted': round(granted, 2), 'reason': reason, **extra}) + '\n')


def credited():
    return _total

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
MAX_TOTAL_CREDIT_S = 3600.0   # raw wall time can therefore never exceed 2 x the budget
# v0.4.32 (Codex review F08): two ledgers. 'reply' = waits logged while the host is waiting for a model reply (provider
# back-off, voided or retried CLI starts); 'host' = waits logged at any other time (tool execution: model-load queue, GPU
# memory). Until v0.4.31 both drew on one 3600 s allowance, so tool waits could use it up and a later provider wait
# inside a reply was then counted as the model's own time.
LEDGERS = ('reply', 'host')
_asked = {k: 0.0 for k in LEDGERS}     # seconds asked for, per ledger
_scope = 'host'


def bind(run):
    global _run, _scope
    _run = run; _scope = 'host'
    for k in LEDGERS: _asked[k] = 0.0


def scope(name):
    """Which ledger the next credits go to. round_rules.PolicyClock sets 'reply' while a model reply is awaited."""
    global _scope
    if name not in LEDGERS: raise ValueError('ledger must be reply or host')
    with _lock: _scope = name


def credit(seconds, reason, **extra):
    seconds = float(seconds)
    if seconds <= 0: return
    with _lock:
        ledger = _scope; before = min(_asked[ledger], MAX_TOTAL_CREDIT_S); _asked[ledger] += seconds
        granted = min(_asked[ledger], MAX_TOTAL_CREDIT_S) - before
        if _run is not None:
            with (_run/'budget-credits.jsonl').open('a') as f:
                f.write(json.dumps({'at': time.time(), 'seconds': round(seconds, 2), 'granted': round(granted, 2), 'reason': reason,
                                    'ledger': ledger, **extra}) + '\n')


def credited():
    """All credited waits, at most MAX_TOTAL_CREDIT_S in total: the number --policy-time-counts wall subtracts (the rule
    of v0.4.24-v0.4.28, unchanged)."""
    return min(sum(_asked.values()), MAX_TOTAL_CREDIT_S)


def credited_reply():
    """Credited waits that happened while a model reply was awaited (own allowance of MAX_TOTAL_CREDIT_S): the number
    --policy-time-counts model subtracts from the reply waits."""
    return min(_asked['reply'], MAX_TOTAL_CREDIT_S)


def uncredited():
    """Seconds of logged waits beyond an allowance, per ledger and for the single total used by wall counting. Reply
    waits beyond their allowance count as policy time; the report says how many seconds that was."""
    out = {k: round(max(0.0, _asked[k] - MAX_TOTAL_CREDIT_S), 2) for k in LEDGERS}
    out['wall_total'] = round(max(0.0, sum(_asked.values()) - MAX_TOTAL_CREDIT_S), 2)
    return out

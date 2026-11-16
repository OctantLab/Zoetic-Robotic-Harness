"""Rules of one round of a model run that need no simulator (v0.4.29): what the policy time counts, and what happens
to the calls of a reply written after a call that did not finish as asked. Used by formal_worker.py."""
import time

import prompt_mode

COUNTS = ('model', 'wall')
MODEL_NOTE = 'policy_seconds_used counts the time of your own replies, not the time the host takes to run tool calls; '


class PolicyClock:
    """Policy time of one task run.

    counts='model' (default from v0.4.29, user 2026-11-15): the seconds the host waits for each reply, minus the
    host/provider waits logged during that wait (budget.py: capacity back-off, voided or retried CLI starts).
    counts='wall' (v0.4.24 to v0.4.28): all time since the first round minus every logged wait, so the host running tool
    calls used up the limit (acceptance batch of 11-13, four lanes: the model's own time was 31-66% of what was counted).
    """
    def __init__(self, counts, credited, now=time.monotonic):
        if counts not in COUNTS: raise ValueError('policy_time_counts must be model or wall')
        self.counts = counts; self.credited = credited; self.now = now; self.started = now(); self.model_s = 0.; self._asked = None

    def asked(self):
        self._asked = (self.now(), self.credited())

    def answered(self):
        """Close the wait opened by asked(); returns (seconds waited, seconds of it that are the model's own)."""
        at, credit = self._asked; self._asked = None
        waited = self.now() - at; own = max(0., waited - (self.credited() - credit)); self.model_s += own
        return waited, own

    def elapsed(self):
        return self.model_s if self.counts == 'model' else self.now() - self.started - self.credited()

    def note(self):
        return 'no new round starts after the time or round limit; ' + (MODEL_NOTE if self.counts == 'model' else '') + 'one tick is 0.04 s of simulation'


def skip_reason(name, interrupt, last_round):
    """None when the call is run; otherwise the reason given to the policy for not running it.

    After a call of a reply did not finish as asked (``interrupt`` says which and why), the calls written after it are not
    run: they were planned for a state the robot is not in. v0.4.29 (acceptance batch of 11-13):
    - observe is still run. It moves nothing and is what the policy needs next; it used to be skipped.
    - finish_episode is held back like the rest, because it was written before that result was known. It used to be
      accepted in the same reply (play_Xylophone/formal-16c62a15 round 12: the move stopped part-way, observe was skipped,
      the declaration was accepted). When no further round can start (``last_round``) it is still accepted.
    """
    if not interrupt or name == 'observe' or (name == 'finish_episode' and last_round): return None
    why = 'not executed: ' + interrupt
    if name == 'finish_episode': why += '; this finish_episode was written before that result was known and was not accepted'
    return why + prompt_mode.guide('; re-plan from the measured state')

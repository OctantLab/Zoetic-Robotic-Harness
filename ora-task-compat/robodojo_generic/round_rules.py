"""Rules of one round of a model run that need no simulator (v0.4.29): what the policy time counts, and what happens
to the calls of a reply written after a call that did not finish as asked. v0.4.31: what a prompt says about the
run's budgets. Used by formal_worker.py and formal_cli.py."""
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
    def __init__(self, counts, credited, now=time.monotonic, reply_credited=None, scope=None):
        """credited: all credited waits (wall counting). reply_credited: the waits credited while a reply was awaited
        (budget.credited_reply; v0.4.32, Codex review F08) - without it `credited` is used, as in v0.4.29-v0.4.31.
        scope: budget.scope, told 'reply' while a reply is awaited and 'host' otherwise."""
        if counts not in COUNTS: raise ValueError('policy_time_counts must be model or wall')
        self.counts = counts; self.credited = credited; self.now = now; self.started = now(); self.model_s = 0.; self._asked = None
        self.reply_credited = reply_credited or credited; self.scope = scope or (lambda name: None)

    def asked(self):
        self.scope('reply'); self._asked = (self.now(), self.reply_credited())

    def answered(self):
        """Close the wait opened by asked(); returns (seconds waited, seconds of it that are the model's own)."""
        at, credit = self._asked; self._asked = None
        waited = self.now() - at; own = max(0., waited - (self.reply_credited() - credit)); self.model_s += own
        self.scope('host')
        return waited, own

    def close_open_wait(self):
        """v0.4.35 (Codex review R02): a task run that ends on an error while a model call is open still counts that wait.
        Returns (seconds waited, seconds of it that are the model's own), or None when no call was open."""
        return self.answered() if self._asked is not None else None

    def elapsed(self):
        return self.model_s if self.counts == 'model' else self.now() - self.started - self.credited()

    def note(self):
        return 'no new round starts after the time or round limit; ' + (MODEL_NOTE if self.counts == 'model' else '') + 'one tick is 0.04 s of simulation'


# v0.4.31 (user 2026-11-15: "do not tell the LLM about planning its time, telling it is no use; the harness keeps count
# itself"). The thinking-time limit is applied by the host exactly as before and is not shown to the model: no seconds in
# run_status, no time in the note, the manual sentence and the lead-in. --tell-policy-time restores the text of
# v0.4.30 and earlier, word for word. Rounds and simulation ticks are still shown.
ROUND_NOTE = 'no new round starts after the round limit; one tick is 0.04 s of simulation'
MANUAL_TIME = ('no new call after 40 rounds or 3600s.', 'no new call after 40 rounds.')
LEAD_TIME = ('run_status (round, time and simulation ticks used and allowed)', 'run_status (round and simulation ticks used and allowed)')


def run_status(turn, episode, clock, allowed_s, tell_time):
    """The run_status block of one prompt. With tell_time the keys, their order and the note are those of v0.4.29-v0.4.30."""
    out = {'round': turn, 'rounds_allowed': 40, 'rounds_left_after_this': 39 - turn}
    if tell_time: out.update(policy_seconds_used=round(clock.elapsed()), policy_seconds_allowed=allowed_s)
    out.update(native_control_ticks_used=episode.ticks_used, native_control_ticks_allowed=episode.ticks_allowed,
               note=clock.note() if tell_time else ROUND_NOTE)
    return out


def manual_text(text, tell_time):
    """The system text with or without its two mentions of the thinking time. Unchanged text when tell_time."""
    if tell_time: return text
    for old, new in (MANUAL_TIME, LEAD_TIME): text = text.replace(old, new)
    return text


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


SMOKE_REQUIRED = ('observe', 'compute', 'finish_episode'); SMOKE_MOVES = ('move_pose', 'move_to')


def execution_status(value):
    """execution_status of a tool result, wherever the tool put it.

    Three shapes exist: at the top level; under 'result'; and, for every tool that goes through the action channel in a
    task run, under 'action_result' -> 'result' ({'tool_result': {'status': 'submitted', ...}, 'action_result': {'state':
    'completed', 'result': {'execution_status': 'reached', ...}}, 'observation_id': ...}). v0.4.46 read the first two
    only, so the interface self-test could not see that a move had reached its target: the strict self-test
    push_T/smoke-875a9575 (v0.4.48) ended as not passed although its move_pose had reached. v0.4.49 reads all three."""
    if not isinstance(value, dict): return None
    action = value.get('action_result') if isinstance(value.get('action_result'), dict) else {}
    for holder in (value, value.get('result'), action.get('result'), action):
        if isinstance(holder, dict) and holder.get('execution_status'): return holder['execution_status']
    return None


def smoke_checks(tool_checks, finish_written, reason):
    """What the interface self-test (--mode smoke) requires of the tools, one named check each (v0.4.46).

    Codex review 2026-11-17, item 04: until v0.4.45 the test looked at the names of the tools that had been *called*, and at
    whether any action at all had reached its target. A compute that returned success false or raised, and a
    finish_episode that failed without writing the declaration, still passed. Each required tool must now have returned
    with success, a move tool must have returned with success and its own result must say "reached", the declaration file
    must exist, and the run must have stopped because of it."""
    good = [c for c in tool_checks if c.get('returned') and c.get('success')]
    names = {c.get('name') for c in good}
    checks = {name + '_returned_with_success': name in names for name in SMOKE_REQUIRED}
    checks['a_move_returned_with_success_and_its_own_result_says_reached'] = any(
        c.get('name') in SMOKE_MOVES and c.get('execution_status') == 'reached' for c in good)
    checks['finish_declaration_written'] = bool(finish_written)
    checks['stopped_because_of_the_declaration'] = reason == 'policy_declaration'
    return checks

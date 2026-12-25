"""T2 step 5: the stop rule of the execution channel is backend_protocol.StopCondition, put into the control loop by the
backend. The reference below is the wrapper ActionChannel.__init__ installed until v0.4.18, kept verbatim; every scenario
runs through both and must give the same control-period counts, the same arrival-test calls and the same stop state."""
import itertools
import re
import time
import types
from pathlib import Path

import pytest

import backend_isaac as B
import backend_protocol as P
import formal_execution as FE

HERE = Path(__file__).resolve().parent


class OldChannel:
    """Verbatim copy of the stop part of ActionChannel.__init__ (v0.4.18), with begin/end as execute() did them."""
    def __init__(self, session, tick_deadline):
        self.cancelled = set(); self.active = None; self.cancel_after_ticks = None; self.tick_deadline = tick_deadline
        original = session._run_native_control
        def run_control(**kwargs):
            if self.active in self.cancelled: return 0
            previous = kwargs['reached']
            def stop(measured):
                if self.tick_deadline:
                    self.ticks_in_action = getattr(self, 'ticks_in_action', 0) + 1
                    if self.ticks_in_action > FE.ACTION_TICK_LIMIT or time.monotonic() - self.started > FE.ACTION_WALL_LIMIT_S: self.cancelled.add(self.active)
                elif time.monotonic() - self.started > 120: self.cancelled.add(self.active)
                if self.cancel_after_ticks is not None:
                    self.cancel_after_ticks -= 1
                    if self.cancel_after_ticks <= 0: self.cancelled.add(self.active)
                return self.active in self.cancelled or previous(measured)
            return original(**{**kwargs, 'reached': stop})
        session._run_native_control = run_control
    def begin(self, identifier): self.active = identifier; self.started = time.monotonic(); self.ticks_in_action = 0
    def end(self): self.active = None
    def cancel(self, identifier): self.cancelled.add(identifier)
    def ticks(self): return getattr(self, 'ticks_in_action', 0)


class NewChannel:
    """The real ActionChannel on a fake session, driven the way execute() drives it."""
    def __init__(self, session, tick_deadline, tmp):
        session.config = {'toolset': 'composite'} if tick_deadline else {}
        self.channel = FE.ActionChannel(tmp, session); self.channel.tick_deadline = tick_deadline
    cancelled = property(lambda self: self.channel.cancelled)
    active = property(lambda self: self.channel.active)
    def _get(self): return self.channel.cancel_after_ticks
    def _set(self, value): self.channel.cancel_after_ticks = value
    cancel_after_ticks = property(_get, _set)
    def begin(self, identifier): self.channel.stop.begin(identifier)
    def end(self): self.channel.stop.end()
    def cancel(self, identifier): self.channel.stop.request_cancel(identifier)
    def ticks(self): return self.channel.stop.ticks


def fake_session():
    """Control loop with the shape of RobodojoSession._run_native_control: one period, then the arrival test."""
    log = []
    def loop(**kw):
        used = 0
        while used < kw['budget']:
            used += 1; log.append(('period', kw['segment'], used))
            if kw['reached']({'period': used}): break
        return used
    session = types.SimpleNamespace(_run_native_control=loop, config={})
    B.attach(session)
    return session, log


def drive(make, script):
    """script: list of steps; returns everything observable."""
    session, log = fake_session(); channel = make(session); seen = []; arrivals = []
    def arrival(after):
        def reached(measured):
            arrivals.append(measured['period']); return measured['period'] >= after
        return reached
    for step in script:
        kind = step[0]
        if kind == 'begin': channel.begin(step[1])
        elif kind == 'end': channel.end()
        elif kind == 'cancel': channel.cancel(step[1])
        elif kind == 'after': channel.cancel_after_ticks = step[1]
        elif kind == 'limits': FE.ACTION_TICK_LIMIT, FE.ACTION_WALL_LIMIT_S = step[1], step[2]
        elif kind == 'control':
            used = session.backend.run_control(action_id='x', segment=step[1], budget=step[2], reached=arrival(step[3]))
            seen.append(('used', step[1], used, sorted(map(str, channel.cancelled)), channel.cancel_after_ticks, channel.ticks(), channel.active))
    return seen, arrivals, log


SCRIPTS = {
    'runs_to_arrival': [('begin', 'a'), ('control', 's1', 20, 7), ('end',)],
    'budget_ends_first': [('begin', 'a'), ('control', 's1', 5, 9), ('end',)],
    'cancel_after_1': [('after', 1), ('begin', 'a'), ('control', 's1', 20, 7), ('control', 's2', 20, 3), ('end',), ('after', None), ('begin', 'b'), ('control', 's1', 20, 4), ('end',)],
    'cancel_after_4_two_segments': [('after', 4), ('begin', 'a'), ('control', 's1', 20, 3), ('control', 's2', 20, 6), ('control', 's3', 20, 2), ('end',)],
    'cancel_after_stays_at_zero_for_later_actions': [('after', 2), ('begin', 'a'), ('control', 's1', 9, 8), ('end',), ('begin', 'b'), ('control', 's1', 9, 8), ('end',), ('begin', 'c'), ('control', 's1', 9, 8), ('end',)],
    'requested_cancel_before_start': [('begin', 'a'), ('cancel', 'a'), ('control', 's1', 20, 7), ('end',), ('begin', 'b'), ('control', 's1', 20, 2), ('end',)],
    'tick_limit': [('limits', 6, 900), ('begin', 'a'), ('control', 's1', 4, 99), ('control', 's2', 20, 99), ('control', 's3', 20, 1), ('end',), ('begin', 'b'), ('control', 's1', 20, 3), ('end',)],
    'tick_limit_restored_mid_run': [('limits', 3, 900), ('begin', 'a'), ('control', 's1', 20, 99), ('end',), ('limits', 500, 900), ('begin', 'b'), ('control', 's1', 20, 12), ('end',)],
    'wall_limit_zero': [('limits', 500, 0.), ('begin', 'a'), ('control', 's1', 20, 7), ('end',), ('limits', 500, 900), ('begin', 'b'), ('control', 's1', 20, 7), ('end',)],
    'tick_limit_and_cancel_after': [('limits', 5, 900), ('after', 9), ('begin', 'a'), ('control', 's1', 20, 99), ('end',), ('begin', 'b'), ('control', 's1', 20, 99), ('end',), ('begin', 'c'), ('control', 's1', 20, 99), ('end',)],
    'control_outside_an_action_after_one_ran': [('begin', 'a'), ('control', 's1', 20, 3), ('end',), ('control', 'loose', 6, 4), ('after', 2), ('control', 'loose2', 6, 5), ('control', 'loose3', 6, 5)],
}


@pytest.fixture(autouse=True)
def restore_limits():
    saved = FE.ACTION_TICK_LIMIT, FE.ACTION_WALL_LIMIT_S
    yield
    FE.ACTION_TICK_LIMIT, FE.ACTION_WALL_LIMIT_S = saved


@pytest.mark.parametrize('name,tick_deadline', list(itertools.product(sorted(SCRIPTS), (True, False))))
def test_same_as_the_wrapper_the_channel_had(name, tick_deadline, tmp_path):
    script = SCRIPTS[name]; saved = FE.ACTION_TICK_LIMIT, FE.ACTION_WALL_LIMIT_S
    old = drive(lambda s: OldChannel(s, tick_deadline), script)
    FE.ACTION_TICK_LIMIT, FE.ACTION_WALL_LIMIT_S = saved
    new = drive(lambda s: NewChannel(s, tick_deadline, tmp_path), script)
    assert new == old
    assert old[0], 'scenario produced no control call'


def test_scenarios_reach_every_branch(tmp_path):
    """The scripts are only a regression if they stop for each reason at least once."""
    def result(name, tick_deadline=True):
        seen, arrivals, log = drive(lambda s: NewChannel(s, tick_deadline, tmp_path), SCRIPTS[name]); return seen
    assert result('runs_to_arrival')[0][2] == 7 and result('runs_to_arrival')[0][3] == []
    assert result('cancel_after_1')[0][2:4] == (1, ['a']) and result('cancel_after_1')[1][2] == 0          # second segment not started
    assert result('requested_cancel_before_start')[0][2] == 0
    assert [r[2] for r in result('tick_limit')][:3] == [4, 3, 0]                                              # 4 + 3 = limit 6 passed on period 7
    assert result('tick_limit', tick_deadline=False)[1][2] == 20                                              # no tick limit outside the composite set
    assert result('wall_limit_zero')[0][2] == 1 and result('wall_limit_zero')[1][2] == 7
    assert [r[2] for r in result('cancel_after_stays_at_zero_for_later_actions')] == [2, 1, 1]


def test_arrival_test_is_not_evaluated_on_the_period_that_stops(tmp_path):
    """The line executor's arrival callback advances its waypoint; it must not run on a period that is cancelled."""
    seen, arrivals, log = drive(lambda s: NewChannel(s, True, tmp_path), SCRIPTS['cancel_after_4_two_segments'])
    assert arrivals == [1, 2, 3]            # s1 arrives on period 3; s2 stops on its first period (4th overall) without asking
    assert [x[2] for x in seen] == [3, 1, 0]


def test_stop_condition_is_pure_and_takes_its_clock():
    now = [100.]; stop = P.StopCondition(lambda: (None, 120), clock=lambda: now[0])
    stop.begin('a'); assert stop.tick() is False and stop.ticks == 0
    now[0] = 220.5; assert stop.wall_exceeded() and stop.tick() is True and stop.cancelled == {'a'}
    stop.end(); assert stop.active is None and stop.stopped is False
    counted = P.StopCondition(lambda: (2, 900), clock=lambda: 0.); counted.begin('b')
    assert [counted.tick() for _ in range(3)] == [False, False, True] and counted.ticks == 3


def test_control_loop_is_wrapped_only_in_the_backend():
    hits = {p.name for p in HERE.glob('*.py') if not p.name.startswith('test_') and '_run_native_control' in p.read_text()}
    assert hits == {'backend_isaac.py'}
    source = (HERE / 'formal_execution.py').read_text()
    assert 'guard_control(self.stop)' in source and not re.search(r'session\._run_native_control\s*=', source)
    assert 'guard_control' in P.POLICY_METHODS and B.COVERAGE['guard_control'] == 'in_backend'


def test_channel_names_used_by_host_checks_still_work(tmp_path):
    session, _ = fake_session(); channel = FE.ActionChannel(tmp_path, session)
    assert channel.active is None and channel.cancelled == set() and channel.cancel_after_ticks is None
    channel.cancel_after_ticks = 3; assert channel.stop.cancel_after_ticks == 3
    channel.stop.begin('a'); assert channel.active == 'a' and channel.started == channel.stop.started
    assert channel.limits() == ((FE.ACTION_TICK_LIMIT, FE.ACTION_WALL_LIMIT_S) if channel.tick_deadline else (None, 120))

"""v0.4.32 offline tests: fixes for the Codex review of v0.4.31 (findings F01, F05, F07-F11)."""
import importlib
import json
import re
from pathlib import Path

import pytest

import round_rules

HERE = Path(__file__).resolve().parent


# ---- F01: surface_pinch stops on a cancelled / failed press step; status() reads the whole-tool outcome ---------------------
def test_pinch_goes_on_only_after_a_contact_stop():
    import pinch_tools as pt
    for name in ('open', 'above', 'near', 'press_0', 'press_1', 'close', 'lift'):
        assert pt.stage_allows_next(name, 'reached') and pt.stage_allows_next(name, 'completed')
        for bad in ('cancelled', 'failed', 'refused', 'planner_failed', 'aborted', None):
            assert not pt.stage_allows_next(name, bad), (name, bad)
    # contact stop on the support; from v0.4.35 the failure code decides (test_v0435.py), a bare not_reached no longer continues
    assert pt.stage_allows_next('press_0', 'not_reached', 'controller_stalled') and pt.stage_allows_next('press_1', 'not_reached', 'controller_stalled')
    assert not pt.stage_allows_next('near', 'not_reached') and not pt.stage_allows_next('lift', 'not_reached')
    source = (HERE/'pinch_tools.py').read_text()
    assert 'if not _allows(stages[-1]): break' in source and "not name.startswith('press_'): break" not in source


def test_pinch_is_not_completed_when_a_press_was_cancelled():
    import pinch_tools as pt
    names = ('open', 'above', 'near', 'press_0', 'press_1', 'close', 'lift')
    stages = lambda **other: [{'stage': n, 'execution_status': other.get(n, 'reached'),
                               'failure_code': 'controller_stalled' if other.get(n) == 'not_reached' else None} for n in names]
    assert pt.completed_all(stages(), 7) and pt.completed_all(stages(press_0='not_reached', press_1='not_reached'), 7)
    assert not pt.completed_all(stages(press_0='cancelled'), 7)          # the case of the review: later stages reached
    assert not pt.completed_all(stages(lift='not_reached'), 7) and not pt.completed_all(stages()[:4], 7)


def program_status():
    import program_tools
    source = program_tools.RUNNER if hasattr(program_tools, 'RUNNER') else next(v for v in vars(program_tools).values() if isinstance(v, str) and 'def status(r):' in v)
    body = source[source.index('def status(r):'):source.index('_ns = {')]
    scope = {}; exec(body, scope); return scope['status']


def test_program_status_reads_executed_and_completed_all_stages():
    status = program_status()
    assert status({'executed': True, 'completed_all_stages': True, 'stages': []})['ok'] is True
    out = status({'executed': True, 'completed_all_stages': False, 'stopped_at_stage': 'press_0'})
    assert out['ok'] is False and out['completed_all_stages'] is False and out['stopped_at_stage'] == 'press_0'
    assert status({'executed': False, 'reason': 'no orientation family'})['ok'] is False
    assert status({'reached': True})['ok'] is True and status({'observation_id': 'x'})['ok'] is True        # other tools unchanged


# ---- F05: a started model call is registered when no reply came back -------------------------------------------------------
def test_worker_registers_attempts_without_a_reply():
    worker = (HERE/'formal_worker.py').read_text()
    assert 'clock.asked();asked.append(turn)' in worker and worker.index('asked.append(turn)') < worker.index('calls.append(response')
    assert "save(run/'model-attempts.json',attempts)" in worker and 'if calls or asked:' in worker and '\n        if calls:\n' not in worker
    assert "'round_without_reply':asked[-1] if len(asked)>len(calls) else None" in worker and 'model_calls_started=len(asked)' in worker
    assert worker.count('**attempts}') == 3 or worker.count('**attempts') >= 4          # ledger status (built / not built) and experience status


# ---- F07: a calibration plan that raised or does not exist is not a passed check -------------------------------------------
def test_calibration_outcome():
    cb = pytest.importorskip('calibration_bench')
    names = cb.plan_names()
    assert 'empty_close' in names and 'line_motion' in names and cb.unknown_plans(['empty_close', 'nope']) == ['nope']
    good = {'empty_close': {'result': {'rows': []}, 'wall_s': 1.}, '_meta': {'tool_calls': 3}}
    assert cb.outcome(['empty_close'], good)['passed'] is True
    raised = {'nope': {'result': {'error': 'Traceback ... AttributeError'}, 'wall_s': 0.}, '_meta': {'tool_calls': 0}}
    out = cb.outcome(['nope'], raised)
    assert out['passed'] is False and list(out['plan_errors']) == ['nope']
    out = cb.outcome(['empty_close', 'tracking'], good)
    assert out['passed'] is False and out['plans_not_run'] == ['tracking']
    refusal = {'table_contact': {'result': {'rows': [{'refused': True, 'failure_code': 'contact'}]}, 'wall_s': 2.}}       # a measured refusal is a result
    assert cb.outcome(['table_contact'], refusal)['passed'] is True


def test_calibration_is_wired():
    worker = (HERE/'formal_worker.py').read_text(); launcher = (HERE/'launch_formal.py').read_text(); bench = (HERE/'calibration_bench.py').read_text()
    assert "**_cb.outcome(cfg['calibration_plans'],result)" in worker
    assert not re.search(r"plan_errors=\{[^\n]*passed=True", worker)
    assert "--calibration-plans: unknown plan" in launcher and "unknown calibration plan" in bench
    found = sorted(set(re.findall(r'^    def plan_(\w+)\(self', bench, re.M)))
    assert {'empty_close', 'width_scan', 'hold_carry', 'contact_descent', 'tracking', 'repeat_cycle', 'camera_check', 'line_motion',
            'first_moves', 'table_contact', 'table_sweep', 'stop_conditions'} <= set(found)                 # every name the launcher help lists


# ---- F08: waits during a reply have their own allowance ----------------------------------------------------------------------
def fresh_budget():
    import budget
    importlib.reload(budget); budget.bind(None); return budget


def test_tool_waits_do_not_use_up_the_reply_allowance():
    budget = fresh_budget(); now = [0.]
    clock = round_rules.PolicyClock('model', budget.credited, now=lambda: now[0], reply_credited=budget.credited_reply, scope=budget.scope)
    budget.credit(5000, 'gpu_memory_wait')                               # tool execution: more than a whole allowance
    assert budget.credited() == 3600 and budget.credited_reply() == 0 and budget.uncredited() == {'reply': 0.0, 'host': 1400.0, 'wall_total': 1400.0}
    clock.asked(); now[0] += 65; budget.credit(60, 'provider_at_capacity_backoff'); waited, own = clock.answered()
    assert waited == 65 and own == 5 and clock.model_s == 5              # the case of the review: was 65
    budget.credit(10, 'model_load_lock_queue')                           # after the reply: host ledger again
    assert budget.credited_reply() == 60


def test_reply_allowance_is_bounded_and_reported():
    budget = fresh_budget(); now = [0.]
    clock = round_rules.PolicyClock('model', budget.credited, now=lambda: now[0], reply_credited=budget.credited_reply, scope=budget.scope)
    clock.asked(); now[0] += 4000; budget.credit(3900, 'provider_at_capacity_backoff'); waited, own = clock.answered()
    assert own == 400 and budget.uncredited()['reply'] == 300            # 300 s beyond the allowance count as policy time, and are reported


def test_wall_counting_subtracts_what_it_did_before():
    budget = fresh_budget(); now = [0.]
    clock = round_rules.PolicyClock('wall', budget.credited, now=lambda: now[0], reply_credited=budget.credited_reply, scope=budget.scope)
    budget.credit(100, 'gpu_memory_wait'); clock.asked(); budget.credit(50, 'cli_attempt_failed_and_retried'); now[0] += 400; clock.answered()
    assert budget.credited() == 150 and clock.elapsed() == 250
    budget.credit(9000, 'gpu_memory_wait'); assert budget.credited() == 3600          # one total allowance, as in v0.4.24-v0.4.28
    with pytest.raises(ValueError): budget.scope('other')


def test_credit_file_names_the_ledger(tmp_path):
    import budget
    importlib.reload(budget); budget.bind(tmp_path)
    budget.credit(3, 'gpu_memory_wait'); budget.scope('reply'); budget.credit(2, 'provider_at_capacity_backoff'); budget.scope('host')
    rows = [json.loads(line) for line in (tmp_path/'budget-credits.jsonl').read_text().splitlines()]
    assert [(r['ledger'], r['granted']) for r in rows] == [('host', 3.0), ('reply', 2.0)]
    budget.bind(None)


def test_clock_without_the_new_arguments_behaves_as_in_v0429():
    credit = [0.]; now = [0.]
    clock = round_rules.PolicyClock('model', lambda: credit[0], now=lambda: now[0])
    clock.asked(); now[0] += 30; credit[0] += 10; assert clock.answered() == (30, 20)


# ---- F09: under wall counting the time is read again at every call -----------------------------------------------------------
def test_finish_is_judged_with_the_time_at_that_call():
    worker = (HERE/'formal_worker.py').read_text()
    assert 'last_round or elapsed()>=BUDGET_S or session.is_terminal)' in worker
    # the rule itself: after a call that did not finish, finish_episode is accepted once no further round can start
    assert round_rules.skip_reason('finish_episode', 'carry_to stopped before its target', False) is not None
    assert round_rules.skip_reason('finish_episode', 'carry_to stopped before its target', True) is None


# ---- F10: the fake backend does not move after abort ---------------------------------------------------------------------------
def test_fake_backend_does_not_move_after_abort():
    fake = pytest.importorskip('backend_fake')
    source = (HERE/'backend_fake.py').read_text()
    assert 'while used < budget and self.ticks < self.ticks_allowed and not self._aborted:' in source
    made = None
    for name in ('FakeBackend',):
        cls = getattr(fake, name, None)
        if cls is None: continue
        try: made = cls()
        except TypeError: made = None
    if made is None: pytest.skip('FakeBackend needs arguments this test does not know')
    arm = made.arms[0]; start = made.q[arm].copy(); target = start.copy(); target[0] += .05
    control = {made.arm_key(arm): {'position': target.tolist()}}
    made.abort('test'); assert made.is_terminal
    used = made.run_control(action_id='a', control=control, reached=lambda measured: False, budget=6)
    assert used == 0 and made.ticks == 0 and (made.q[arm] == start).all()


def test_fake_backend_stops_when_aborted_during_a_move():
    fake = pytest.importorskip('backend_fake')
    try: made = fake.FakeBackend()
    except TypeError: pytest.skip('FakeBackend needs arguments this test does not know')
    arm = made.arms[0]; target = made.q[arm].copy(); target[0] += 1.
    seen = []
    def reached(measured):
        seen.append(1)
        if len(seen) == 2: made.abort('during the move')
        return False
    used = made.run_control(action_id='a', control={made.arm_key(arm): {'position': target.tolist()}}, reached=reached, budget=20)
    assert used == 2 and made.ticks == 2


# ---- F11: the interface smoke check does not ask for depth when the depth camera is off ---------------------------------------
def test_smoke_text_follows_the_depth_switch():
    cli = (HERE/'formal_cli.py').read_text()
    assert "('all three full depth arrays' if tools.session.config.get('depth_camera') is not False else 'all three RGB images and their calibration files')+' and the robot URDF. " in cli
    assert cli.count('read all three full depth arrays and the robot URDF') == 1          # the model-tool check (needs depth) keeps its sentence


def test_unknown_calibration_plan_is_refused_before_a_run_folder_exists():
    launcher = (HERE/'launch_formal.py').read_text()
    assert launcher.index('--calibration-plans: unknown plan') < launcher.index('ensure_storage(min_free_gib=8)') < launcher.index("run=new_run(")

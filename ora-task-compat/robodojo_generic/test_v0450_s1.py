"""v0.4.50 (s1): findings 05 and 06 of the Codex review of v0.4.49 (2026-11-17).

05 an error on the way out (here: the offline evaluation fails to save after it closed) leaves both pass fields false
   and a non-zero exit code; a run_error run is never written as passed
06 a physics step count of 'unknown' reaches the model with the failed action's id and terminal state through the
   composite tools, and a clock read failure inside the tool audit does not lose the audit line
"""
import json, sys, time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tools')); sys.path.insert(0, str(HERE.parents[1]))


# ---- 05 ----------------------------------------------------------------------------------------------------------------------
def _acceptance_run(tmp_path, monkeypatch, finish):
    """The real formal_worker.main on the acceptance path, with the simulator, the backend and the tools replaced."""
    import formal_worker, formal_cli
    from isaac_storage import atomic_write_text
    run = tmp_path/'run'
    for sub in ('runtime', 'public', 'receipts', 'control', 'action-results'): (run/sub).mkdir(parents=True)
    config = dict(task='cpu_case', robot='b601', model_backends='disabled', toolset='classic', private_marker_test=False)
    atomic_write_text(run/'config.json', json.dumps(config))
    backend = NS(budget=lambda: NS(ticks_allowed=40), task_instruction=lambda: 'Host acceptance control')
    session = NS(config=config, backend=backend, start=lambda: None, close=lambda: None)
    guard = NS(closed=False, attempted=0)
    def guard_finish():
        guard.attempted += 1
        return finish(guard)
    guard.finish = guard_finish
    host = NS(start_scoring=lambda: guard, episode_limits=lambda: {'ticks_allowed': 40}, close_diagnostics=lambda: None,
              flush_diagnostics=lambda: None, capture_initial_task_instruments=lambda run, observation: None)
    publisher = NS(public=run/'public', current={'observation_id': 'control'}, publish=lambda: None)
    monkeypatch.chdir(tmp_path); (tmp_path/'ORA').mkdir()
    monkeypatch.setattr(formal_worker, 'ROOT', tmp_path)       # main() changes into ROOT/'ORA'
    monkeypatch.setattr(sys, 'argv', ['formal_worker.py', '--run', str(run), '--mode', 'acceptance'])
    monkeypatch.setattr(formal_worker, 'require_data_path', lambda p: Path(p).resolve())
    monkeypatch.setattr(formal_cli, 'fingerprint', lambda *a: {'cpu_fixture': True})
    monkeypatch.setattr(formal_worker, 'Publisher', lambda *a: publisher)
    replacements = {
        'bootstrap': NS(bind_process_paths=lambda p: {'fixture': str(p)}),
        'budget': NS(bind=lambda run: None),
        'prompt_mode': NS(configure=lambda cfg: None),
        'adapter': NS(make_session=lambda *a: session),
        'backend_isaac': NS(prepare_process=lambda *a: None, attach=lambda *a: (backend, host)),
        'formal_execution': NS(ActionChannel=lambda *a: NS(states={}), Recorder=lambda *a: NS(close=lambda: None, flush=lambda: None)),
        'formal_tools': NS(TaskTools=lambda *a: NS(invoke=lambda *x: {'observation_id': 'control'})),
        'acceptance_checks': NS(scenario=lambda *a: {'cpu_control': {'passed': True}}),
        'workstation': NS(apply_estimate=lambda *a: {}),
    }
    for name, module in replacements.items(): monkeypatch.setitem(sys.modules, name, module)
    code = formal_worker.main()
    return code, json.loads((run/'acceptance-report.json').read_text()), guard


def test_a_clean_acceptance_run_still_passes_with_exit_0(tmp_path, monkeypatch):
    def finish(guard):
        guard.closed = True; return {'host_fixture': True}
    code, report, _ = _acceptance_run(tmp_path, monkeypatch, finish)
    assert code == 0 and report['passed'] is True and report['harness_checks_passed'] is True and 'error' not in report


def test_an_offline_evaluation_that_fails_to_save_after_closing_is_not_written_as_passed(tmp_path, monkeypatch):
    def finish(guard):
        guard.closed = True     # as OfflineEvaluation.finish: closed before its output is produced and saved
        raise OSError('host scoring fixture: cannot finish writing evaluation')
    code, report, guard = _acceptance_run(tmp_path, monkeypatch, finish)
    assert report['termination'] == 'run_error' and 'cannot finish writing evaluation' in report['error']
    assert code == 1
    assert report['passed'] is False and report['harness_checks_passed'] is False
    assert guard.attempted == 1


def test_an_offline_evaluation_that_fails_before_closing_is_retried_and_still_not_passed(tmp_path, monkeypatch):
    def finish(guard):
        if guard.attempted == 1: raise OSError('host scoring fixture: output stream unavailable')
        guard.closed = True; return {'host_fixture': True}
    code, report, guard = _acceptance_run(tmp_path, monkeypatch, finish)
    assert code != 0 and report['termination'] == 'run_error'
    assert report['passed'] is False and report['harness_checks_passed'] is False
    assert report['offline_evaluation'].get('after_run_error') is True and guard.attempted == 2


# ---- 06 ----------------------------------------------------------------------------------------------------------------------
def _tools(tmp_path, composite, fail_in, extra_definitions=()):
    """A TaskTools on the CPU session of test_backend whose physics clock raises when read from the files named in fail_in."""
    from test_backend import _session
    import backend_isaac, formal_execution, formal_tools, composite_tools
    from tool_registry import ToolRegistry
    from isaac_storage import atomic_write_text
    from ora.contracts.action import RUNTIME_ACTION_SCHEMA, validate_runtime_action
    run = tmp_path/'run'; control = run/'control'; control.mkdir(parents=True)
    s = _session(toolset='composite' if composite else 'classic')
    backend_isaac.attach(s)
    reads = []
    def clock():
        callers = {Path(sys._getframe(i).f_code.co_filename).name for i in range(1, 4)}
        reads.append(sorted(callers & {'formal_tools.py', 'formal_execution.py'}))
        if callers & fail_in: raise RuntimeError('CPU fixture clock read failed')
        return 40
    s._clock = clock
    s.backend.proprioception = lambda: {'end_effectors': {'left': {}, 'right': {}}}
    channel = formal_execution.ActionChannel(run, s)
    count = {'n': 0}
    def submit(tool, args):
        count['n'] += 1
        raw = {'schema': RUNTIME_ACTION_SCHEMA, 'action_id': f'clock-{count["n"]}', 'observation_id': 'cpu-control',
               'bound_observation_sha256': '1'*64, 'action': 'set_gripper', 'arguments': {'arm': 'left', 'gripper': 1.0}}
        atomic_write_text(control/'submitted-action.json', json.dumps(validate_runtime_action(raw)))
        return {'tool': tool, 'submitted': True}
    t = object.__new__(formal_tools.TaskTools)
    t.session = s; t.run = run; t.control = control; t.channel = channel; t.profile = None
    t.publisher = NS(current={'observation_id': 'cpu-control'}, raw_names={}, started=time.monotonic(), publish=lambda *_: None)
    t.refresh_pointer = lambda: None
    t.runtime = NS(invoke=submit)
    t.registry = ToolRegistry()
    t.registry.add([formal_tools.definition('set_gripper', '', {'targets': {'type': 'object', 'properties': {
        'left': {'type': 'string', 'enum': ['close', 'open']}}, 'additionalProperties': False}}, ['targets']),
        *extra_definitions], 'native')
    t.composite = composite_tools.Composite(t) if composite else None
    return t, run, channel


def _drive():
    return patch('ora.orchestrator.action_executor.execute_runtime_action',
                 return_value={'action_id': 'x', 'action': 'set_gripper', 'execution_status': 'reached', 'target_arms': ['left']})


def test_composite_set_gripper_returns_the_failed_action_when_the_step_count_is_unknown(tmp_path):
    t, run, channel = _tools(tmp_path, True, {'formal_execution.py'})
    with _drive() as drive:
        out = t.invoke('set_gripper', {'targets': {'left': 'close'}})      # raised TypeError until v0.4.49
    res = out['action_result']
    assert res['action_id'] == 'clock-1' and res['state'] == 'failed' and res['terminal'] is True
    assert res['executed_physics_steps'] == 'unknown' and channel.active is None and drive.call_count == 0
    assert 'left' not in t.composite.last_grip                              # a failed close is not remembered
    audit = [json.loads(x) for x in (run/'private-tool-calls.jsonl').read_text().splitlines()]
    assert [a['status'] for a in audit] == ['ok'] and audit[0]['result']['action_result']['action_id'] == 'clock-1'


def test_grasp_and_verify_reports_the_failed_close_with_its_action_id(tmp_path):
    import formal_tools
    grasp = formal_tools.definition('grasp_and_verify', '', {'arm': {'type': 'string', 'enum': ['left', 'right']}}, ['arm'])
    t, run, channel = _tools(tmp_path, True, {'formal_execution.py'}, [grasp])
    with _drive():
        out = t.invoke('grasp_and_verify', {'arm': 'left'})
    close = out['stages'][0]
    assert out['aborted_at'] == 'close' and close['stage'] == 'close'
    # until v0.4.49 the TypeError turned this stage into 'refused' with action_id None
    assert close['action_id'] == 'clock-1' and close['execution_status'] == 'failed' and close['physics_steps'] == 'unknown'
    assert close['failure_code'] == 'action_rejected_or_execution_failed' and channel.active is None


def _composite_alone():
    import composite_tools
    tools = NS(session=NS(config={}, backend=NS()), profile=None)
    return composite_tools.Composite(tools)


def _out(state, steps, inner=None):
    res = {'action_id': 'a1', 'state': state, 'terminal': True, 'executed_physics_steps': steps}
    if inner is not None: res['result'] = inner
    return {'action_result': res}


def test_a_shorter_retry_with_an_unknown_step_count_is_not_retried_again_and_reaches_the_model():
    c = _composite_alone(); calls = []
    first = _out('completed', 0, {'execution_status': 'planner_failed', 'failure_code': 'ik_failed_x'})
    retry = _out('failed', 'unknown')
    def raw(name, args):
        calls.append(args); return first if len(calls) == 1 else retry
    c.raw = raw; c.degradable = lambda name, args: (True, None); c.scale = lambda name, args, f: dict(args, f=f)
    out = c.move('move_pose', {'targets': {}})
    assert len(calls) == 2 and out['action_result']['state'] == 'failed' and out['action_result']['action_id'] == 'a1'
    assert out['auto_degraded']['applied_fraction'] is None
    assert c.interrupt_round == 'move_pose failed planning (ik_failed_x); a shorter retry failed and whether it moved is unknown'


def test_line_motion_and_recover_do_not_compare_an_unknown_step_count():
    c = _composite_alone()
    c.raw = lambda name, args: _out('completed', 'unknown', {'execution_status': 'not_reached', 'failure_code': 'line_blocked'})
    c.move('move_pose', {})
    # v0.4.51: the measured error and the executed fraction follow after '; ' ('unknown' here: the fake receipt has neither)
    assert c.interrupt_round.startswith('move_pose stopped part-way along its straight path (line_blocked); ')
    assert c.interrupt_round.endswith('executed fraction of the streamed path unknown')
    calls = []
    def raw(name, args):
        calls.append(name); return _out('completed', 'unknown', {'failure_code': 'native_action_budget_exhausted'})
    c.raw = raw; c.recover_cost = lambda args: None; c.line = False
    out = c.recover({'targets': {}})
    assert calls == ['recover_pose'] and 'recover_windows' not in out      # not continued while it is unknown whether it moved


def test_the_experience_extract_sums_known_stage_steps_and_says_unknown_otherwise():
    import experience_extract as ex
    result = {'grip_state': 'empty', 'stages': [{'physics_steps': 30}, {'physics_steps': 'unknown'}]}
    assert ex.classify('grasp_and_verify', result)[2]['physics_steps'] == 'unknown'
    result['stages'][1]['physics_steps'] = None
    assert ex.classify('grasp_and_verify', result)[2]['physics_steps'] == 30


def test_a_completed_action_keeps_its_audit_line_when_the_audit_cannot_read_the_clock(tmp_path):
    t, run, channel = _tools(tmp_path, True, {'formal_tools.py'})
    with _drive() as drive:
        out = t.invoke('set_gripper', {'targets': {'left': 'close'}})
    assert out['action_result']['state'] == 'completed' and drive.call_count == 1
    audit = [json.loads(x) for x in (run/'private-tool-calls.jsonl').read_text().splitlines()]
    assert len(audit) == 1 and audit[0]['status'] == 'ok' and audit[0]['sim_s'] == 'unknown'
    assert audit[0]['result']['action_result']['action_id'] == 'clock-1'
    timing = [json.loads(x) for x in (run/'private-tool-timing.jsonl').read_text().splitlines()]
    assert len(timing) == 1 and timing[0]['sim_s'] == 'unknown'


def test_an_unreadable_clock_at_the_start_of_a_tool_call_does_not_stop_the_call(tmp_path):
    """The first read in TaskTools.invoke used to sit outside the try: the call raised and left no audit line."""
    t, run, channel = _tools(tmp_path, False, {'formal_tools.py', 'formal_execution.py'})
    with _drive():
        out = t.invoke('set_gripper', {'targets': {'left': 'close'}})
    assert out['action_result']['state'] == 'failed' and out['action_result']['executed_physics_steps'] == 'unknown'
    audit = [json.loads(x) for x in (run/'private-tool-calls.jsonl').read_text().splitlines()]
    assert len(audit) == 1 and audit[0]['sim_s'] == 'unknown' and audit[0]['result']['action_result']['action_id'] == 'clock-1'

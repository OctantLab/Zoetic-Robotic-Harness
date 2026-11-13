"""v0.4 offline tests: program sandbox (run_program) and the pure parts of the line executor.

Run: PYTHONPATH=$R/ORA $R/ora-runtime/robodojo-runtime/env/bin/python -m pytest -q test_v04.py
"""
import json
import math
import types
from pathlib import Path
import numpy as np
import pytest
import program_tools as P
import line_motion as L


class _Session:
    is_terminal = False

    def __init__(self):
        self.t = 0
        import backend_isaac; backend_isaac.attach(self)   # T2 step 2: program_tools reads the physics step through session.backend
    def _clock(self): return self.t


class _Tools:
    def __init__(self, run):
        self.run = Path(run); self.session = _Session(); self.composite = types.SimpleNamespace(interrupt_round='stale')
        self.publisher = types.SimpleNamespace(current={'observation_id': 'obs-1'}); self.seen = []

    def definitions(self): return [{'name': n} for n in ('move_pose', 'scene_truth', 'run_program', 'finish_episode')]

    def invoke(self, name, args):
        self.seen.append(name)
        if name == 'move_pose':
            self.session.t += 10
            if args.get('boom'): raise ValueError('bad argument')
            return {'action_result': {'result': {'execution_status': 'reached', 'after': {'left': {'pose_xyz_xyzw': [0, 0, args['z'], 0, 0, 0, 1]}}}}}
        return {'objects': [{'label': 'a', 'position_m': [0, 0, .8]}]}


def run(tmp_path, source, **kw):
    tools = _Tools(tmp_path)
    return P.run_program(tools, {'purpose': 't', 'source': source, **kw}), tools


def test_closed_loop_until_condition(tmp_path):
    out, tools = run(tmp_path, "z=0.9\nn=0\nwhile z>0.84:\n    r=call('move_pose',{'z':z-0.02}); z=r['action_result']['result']['after']['left']['pose_xyz_xyzw'][2]; n+=1\n"
                               "log('steps',n)\nresult={'z':round(z,3),'n':n}")
    assert out['termination'] == 'completed' and out['result'] == {'z': .84, 'n': 3} and out['tool_calls_made'] == 3
    assert out['physics_steps'] == 30 and out['log'] == ['steps 3'] and tools.composite.interrupt_round is None
    record = json.loads(next((tmp_path/'program-runs').glob('*/record.json')).read_text())
    assert len(record['calls']) == 3 and record['calls'][0]['name'] == 'move_pose'


def test_blocked_tools_and_limit(tmp_path):
    out, tools = run(tmp_path, "a=call('finish_episode',{'declaration':'x','reason':'y'})\nb=call('run_program',{})\nresult=[a['code'],b['code']]")
    assert out['result'] == ['tool_not_available_in_program'] * 2 and tools.seen == []
    out, _ = run(tmp_path, "for i in range(9): call('scene_truth',{})\nresult='unreached'", max_tool_calls=4)
    assert out['termination'] == 'stopped' and out['stopped'] == 'tool_call_limit' and out['tool_calls_made'] == 4 and out['result'] is None


def test_tool_exception_is_a_result(tmp_path):
    out, _ = run(tmp_path, "result=call('move_pose',{'boom':1,'z':1})")
    assert out['result']['success'] is False and out['result']['physics_advanced'] is True


@pytest.mark.parametrize('source,expected', [
    ("import os\nresult=[os.path.exists('/home'),os.path.exists('/run/media'),os.path.exists('/etc/passwd')]", [False, False, False]),
    ("import socket\ntry:\n    socket.create_connection(('1.1.1.1',53),timeout=2); result='CONNECTED'\nexcept Exception as e:\n    result='refused'", 'refused'),
    ("import os\ntry:\n    os.fork(); result='forked'\nexcept Exception as e:\n    result='no_fork'", 'no_fork'),
    ("try:\n    import numpy; result='numpy'\nexcept Exception:\n    result='stdlib_only'", 'stdlib_only'),
])
def test_sandbox_has_no_host_access(tmp_path, source, expected):
    out, _ = run(tmp_path, source)
    assert out['termination'] == 'completed' and out['result'] == expected


def test_compute_timeout_and_error(tmp_path, monkeypatch):
    monkeypatch.setattr(P, 'THINK_TIMEOUT_S', 2)
    out, _ = run(tmp_path, 'while True: pass')
    assert out['termination'] == 'compute_timeout'
    out, _ = run(tmp_path, 'x=1/0')
    assert out['termination'] == 'error' and 'ZeroDivisionError' in out['error']


def test_line_helpers():
    dense = L.densify([[0, 0, 0], [.05, 0, 0], [.05, .1, 0]])
    assert np.allclose(dense[0], 0) and np.allclose(dense[-1], [.05, .1, 0]) and float(np.max(np.abs(np.diff(dense, axis=0)))) <= L.DENSE_RAD + 1e-9
    pose = [.1, .2, .3, 0, 0, 0, 1]; turned = L.flipped(pose)
    assert turned[:3] == pose[:3] and abs(abs(turned[3]) - 1) < 1e-9          # 180 degrees about local X
    assert np.allclose(np.abs(L.flipped(turned)[3:]), [0, 0, 0, 1], atol=1e-9)
    m = L.joint_margin([[-1, 1], [-3.14, 3.14]], [.2, 3.1], ['j1', 'j6'])
    assert m['joint'] == 'j6' and abs(m['margin_rad'] - .04) < 1e-6


def test_composite_treats_line_codes_as_planning_stops():
    import composite_tools as C
    assert C.planning_failure('line_partial:joint_branch_change') and C.planning_failure('line_blocked:self_collision_path')
    assert not C.planning_failure('controller_stalled')


def test_program_reads_differently_shaped_results(tmp_path):
    # v0.4.3: composites and no-op gripper commands have no action_result; a program reading the primitive shape must not crash.
    out, _ = run(tmp_path, (
        'a = call("move_pose", {"z": 1})\n'
        'missing = a["no_such"]["deeper"]["execution_status"]\n'
        'result = {"missing_is_empty": missing == {}, "ok": status(a)["ok"], "noop_ok": status({"no_op": True})["ok"],\n'
        '          "bad": status({"reached": False})["ok"]}\n'))
    assert out['termination'] == 'completed', out
    assert out['result'] == {'missing_is_empty': True, 'ok': True, 'noop_ok': True, 'bad': False}, out


def test_status_reads_an_action_the_execution_layer_refused_as_not_ok(tmp_path):
    # v0.4.20 (sensor-memory-A): recover_pose refused by a finished episode had no inner result and status() said ok.
    refused = {'tool_result': {'status': 'submitted'}, 'action_result': {'action_id': 'a', 'state': 'failed', 'terminal': True,
               'error': {'code': 'action_rejected_or_execution_failed'}, 'executed_physics_steps': 0}}
    out, _ = run(tmp_path, f'bad = status({refused!r})\ngood = status(call("move_pose", {{"z": 1}}))\n'
                           'result = [bad["ok"], bad["action_state"], bad["failure_code"], good["ok"]]\n')
    assert out['result'] == [False, 'failed', 'action_rejected_or_execution_failed', True], out
    row = P._brief('recover_pose', refused)
    assert row == {'tool': 'recover_pose', 'action_state': 'failed', 'failure_code': 'action_rejected_or_execution_failed'}, row
    assert 'action_state' not in P._brief('move_pose', {'action_result': {'state': 'completed', 'result': {'execution_status': 'reached'}}})


def test_protocol_notes_do_not_state_scoring_conditions_for_xylophone():
    # v0.4.21: the lift between strikes (added in v0.4.20) was withdrawn on the user's instruction of 2026-11-13.
    import protocol_notes as N
    assert N.text('play_Xylophone') == '' and 'play_Xylophone' not in N.TASK
    assert N.text('push_T') == N.GENERAL                      # the old texts stay, for reproducing v0.3.0-v0.4.20 runs
    launcher = (Path(__file__).resolve().parent / 'launch_formal.py').read_text()        # ... but are no longer given unless asked for
    assert "'--protocol-notes',dest='protocol_notes',action='store_true',default=False" in launcher


def test_status_needs_a_success_status_for_anything_that_went_through_the_action_channel(tmp_path):
    # v0.4.21 (Codex review F1): planner_failed and aborted come back with action state "completed" and read as ok.
    def acted(es, state='completed'): return {'tool_result': {}, 'action_result': {'state': state, 'result': {'execution_status': es}}}
    cases = [acted(es) for es in ('reached', 'completed', 'planner_failed', 'aborted', 'plan_rejected', 'not_reached', 'some_new_word')]
    cases += [acted('cancelled', 'cancelled'), {'observation_id': 'o'}, {'no_op': True}, {'reached': True}, {'released': False}]
    out, _ = run(tmp_path, f'result = [status(r)["ok"] for r in {cases!r}]\n')
    assert out['result'] == [True, True, False, False, False, False, False, False, True, True, True, False], out


def test_a_program_cannot_outlive_the_hosts_stop(tmp_path):
    # v0.4.21 (Codex review N2): a program that caught the exception raised by call() kept asking and ended "completed".
    source = ('n = 0\nwhile True:\n    try:\n        call("move_pose", {"z": 1}); n += 1\n'
              '    except BaseException:\n        result = n\n')
    out, tools = run(tmp_path, source, max_tool_calls=2)
    assert out['termination'] == 'stopped' and out['stopped'] == 'tool_call_limit' and out['stop_ignored_by_program'] is True, out
    assert out['tool_calls_made'] == 2 and len(tools.seen) == 2 and out['wall_seconds'] < P.STOP_GRACE_S + 3
    out, _ = run(tmp_path, 'for i in range(5):\n    call("move_pose", {"z": 1}); result = i\n', max_tool_calls=2)
    assert out['termination'] == 'stopped' and out['stopped'] == 'tool_call_limit' and out['result'] == 1 and 'stop_ignored_by_program' not in out, out


def test_a_malformed_tool_entry_is_refused_not_a_crash():
    # v0.4.21 (Codex review F6)
    import formal_cli
    assert formal_cli.tool_entry({'name': 'observe', 'arguments': '{}'}) == ('observe', '{}', None)
    for bad in ({}, {'name': 'observe'}, 42, 'observe', {'name': 7, 'arguments': '{}'}, None):
        name, arguments, problem = formal_cli.tool_entry(bad)
        assert problem and isinstance(name, str), bad
    worker = (Path(__file__).resolve().parent / 'formal_worker.py').read_text()
    assert "name,arguments,problem=tool_entry(tool_call)" in worker and "tool_call['name']" not in worker


def test_read_artifact_refuses_a_fifo_without_waiting(tmp_path):
    # v0.4.21 (Codex review F5): opening a FIFO the CLI made in its writable folder blocked the host for ever.
    import os, threading, formal_io
    public = tmp_path / 'public'; (public / 'work').mkdir(parents=True); os.mkfifo(public / 'work/pipe'); (public / 'work/notes.md').write_text('hello')
    assert formal_io.read_artifact(public, '/work/notes.md')['text'] == 'hello'
    done = []
    def read():
        try: formal_io.read_artifact(public, '/work/pipe')
        except ValueError as exc: done.append(str(exc))
    thread = threading.Thread(target=read, daemon=True); thread.start(); thread.join(3)
    assert done == ['regular files only'], done

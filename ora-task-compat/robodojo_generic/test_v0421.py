"""v0.4.21 offline tests: the defects found by Codex's two module reviews of 2026-11-13 (F3, F4, F7, F8, F9, N1, N3).
The ones about run_program, place_and_release, tool entries and file reads are in test_v04.py / test_composite.py.

Run: python -m pytest -q -p no:cacheprovider test_v0421.py
"""
import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / 'tools'
sys.path.insert(0, str(TOOLS))


# ---- F3: the action channel is released whatever fails -------------------------------------------------------------
def channel(tmp_path, monkeypatch, capture):
    import backend_isaac as B, formal_execution as FE
    clock = {'step': 0}
    def execute_runtime_action(session, action):
        clock['step'] += 10
        return {'action_id': action['action_id'], 'action': action['action'], 'execution_status': 'reached', 'target_arms': ['left']}
    executor = types.ModuleType('ora.orchestrator.action_executor'); executor.execute_runtime_action = execute_runtime_action
    executor.execute_skill_sequence = None
    contracts = types.ModuleType('ora.contracts'); contracts.SKILL_SEQUENCE_ACTION_SCHEMA = 'skill.v1'
    for name, module in (('ora', types.ModuleType('ora')), ('ora.orchestrator', types.ModuleType('ora.orchestrator')),
                         ('ora.orchestrator.action_executor', executor), ('ora.contracts', contracts)):
        monkeypatch.setitem(sys.modules, name, module)
    backend = types.SimpleNamespace(guard_control=lambda stop: None, physics_step=lambda: clock['step'],
                                    proprioception=lambda: {'end_effectors': {'left': {'pose_xyz_xyzw': [0, 0, 1, 0, 0, 0, 1]}}})
    session = types.SimpleNamespace(config={}, backend=backend, robots={'left': None})
    made = FE.ActionChannel(tmp_path, session); made.capture = capture
    return made


def action(n): return {'schema': 'action.v1', 'action_id': f'action-{n}', 'action': 'move_pose', 'arguments': {'targets': {'left': {}}}}


@pytest.mark.parametrize('fail_on', ['first', 'last'])
def test_a_failed_frame_capture_does_not_leave_the_channel_taken(tmp_path, monkeypatch, fail_on):
    calls = []
    class Capture:
        active = None
        def take(self, force):
            calls.append(self.active)
            if (fail_on == 'first' and len(calls) == 1) or (fail_on == 'last' and len(calls) == 2): raise OSError('disk full')
    made = channel(tmp_path, monkeypatch, Capture())
    first = made.execute(action(1))
    assert first['state'] == 'completed' and first['terminal'] and first['recording_errors'] == 1, first
    assert made.active is None and made.capture.active is None
    on_disk = json.loads((tmp_path / 'action-results/action-1.json').read_text())
    assert on_disk['state'] == 'completed' and on_disk['terminal'] is True                     # not left "running" on disk
    private = json.loads((tmp_path / 'private-action-errors/action-1-capture.json').read_text())
    assert private['capture_errors'][0]['frame'] == fail_on
    assert made.execute(action(2))['state'] == 'completed'                                     # the next action is accepted


def test_a_failing_result_file_does_not_leave_the_channel_taken(tmp_path, monkeypatch):
    import formal_execution as FE
    made = channel(tmp_path, monkeypatch, None)
    real = FE.save; state = {'fail': True}
    def save(path, value):
        if state['fail'] and 'action-results' in str(path): raise OSError('storage gone')
        return real(path, value)
    monkeypatch.setattr(FE, 'save', save)
    with pytest.raises(OSError): made.execute(action(1))
    assert made.active is None and made.states['action-1']['public']['terminal'] is True and made.states['action-1']['public']['state'] == 'failed'
    state['fail'] = False
    assert made.execute(action(2))['state'] == 'completed'


# ---- F4: a retry that lost the conversation is sent the full input ---------------------------------------------------
def test_retry_after_a_lost_conversation_sends_the_full_input_again(tmp_path, monkeypatch):
    sys.path.insert(0, str(HERE.parents[1]))          # work/: isaac_storage
    import formal_cli, memory_modes as M
    formal_cli.initialize_imports()
    import native_codex
    run = tmp_path / 'run'; public = run / 'public'; (public / 'history').mkdir(parents=True)
    conversation = M.Conversation(run); conversation.home.mkdir(parents=True)
    conversation.update({'conversation': {'thread_id': '01a1d21d-8d61-7aa0-99a6-316d04f6bf86', 'resumed_thread_id': None}}, 0)   # a thread, but no copy to roll back to
    assert conversation.continued()
    jobs = []
    class Session:
        def __init__(self, *a, **k): pass
        def run(self, job):
            jobs.append(job)
            if len(jobs) == 1: raise native_codex.NativeError('cli transport failed')
            return types.SimpleNamespace(output={'report': {}, 'tool_calls': []}, message={'conversation': {'thread_id': 'new-thread', 'resumed_thread_id': None}})
    monkeypatch.setattr(native_codex, 'NativeCodexSession', Session)
    import budget
    monkeypatch.setattr(budget, 'credit', lambda *a, **k: None)
    rebuilt = []
    def rebuild():
        rebuilt.append(conversation.continued()); return 'SYSTEM', json.dumps({'available_tools': ['observe'], 'conversation_restarted': 'yes'}), []
    formal_cli.call(run, public, json.dumps({'unchanged': 'tool list is at the start of this conversation'}), system='SYSTEM',
                    conversation=conversation, round_index=3, rebuild=rebuild)
    assert rebuilt == [False] and len(jobs) == 2
    assert 'unchanged' in jobs[0]['prompt'] and jobs[0]['conversation']['thread_id'] is not None
    second = json.loads(jobs[1]['prompt'])
    assert second == {'available_tools': ['observe'], 'conversation_restarted': 'yes'} and jobs[1]['conversation']['thread_id'] is None


# ---- F8: triggered condition groups count for the first-met tick -----------------------------------------------------
def test_a_task_with_only_triggered_conditions_gets_a_first_met_tick(tmp_path):
    import backend_isaac as B
    state = {'trigger': [[object(), object()]], 'ticks': 0}
    def step():
        state['ticks'] += 1
        if state['ticks'] == 3: state['trigger'][0].clear()                   # both triggered groups are met on tick 3
    reward = types.SimpleNamespace(step=step, get_reward=lambda final_check=False: [0.0 if state['trigger'][0] else 1.0], check_list=[[]], score_list=[[]],
                                   final_check_list=[[]], trigger_check_list=state['trigger'], get_score=lambda r: [None])
    env = types.SimpleNamespace(reward_manager=reward, take_action_cnt=[0], step_lim=5, success=[False])
    session = types.SimpleNamespace(environment=env, config={'task': 'unit'}, official_terminal=None, original_native_step_limit=5,
                                    _fault=lambda code: None, _persist_receipt=lambda receipt, **kw: receipt, output_root=tmp_path)
    guard = B.IsaacHostPrivate(session).start_scoring()
    for _ in range(4): reward.step()
    value = guard.finish()
    assert guard.first_met_tick == 3 and value['first_tick_all_condition_groups_met'] == 3 and value['met_within_original_tick_limit'] is True
    assert value['original_reward'] == [1.0]


# ---- F7: the comparison no longer hides release and path results -----------------------------------------------------
def test_comparison_sees_a_changed_release_and_a_changed_path_result():
    import baseline_compare as C
    a = {'released': True, 'self_collision_path': 'clear', 'path_clearance': .005, 'place_and_release': {'stop_reason': 'contact'},
         'wall_seconds': 1.0, 'action_id': 'a', 'path': '/x/a.json', 'harness_release': '0.4.20', 'started_unix_s': 1.0}
    b = {'released': False, 'self_collision_path': 'collision', 'path_clearance': -.005, 'place_and_release': {'stop_reason': 'none'},
         'wall_seconds': 2.0, 'action_id': 'b', 'path': '/y/b.json', 'harness_release': '0.4.21', 'started_unix_s': 2.0}
    diff = C.Diff(); diff.walk(a, b, 'receipt'); summary = diff.summary()
    assert summary['numbers_different'] == 1 and set(summary['fields_with_numeric_difference']) == {'path_clearance'}
    assert sorted(entry['where'] for entry in summary['other_difference_list']) == ['receipt/place_and_release/stop_reason', 'receipt/released', 'receipt/self_collision_path']
    same = C.Diff(); same.walk(a, dict(a, wall_seconds=9., action_id='z', path='/q', harness_release='x', started_unix_s=5.), 'receipt')
    assert same.summary()['numbers_different'] == 0 and same.summary()['other_differences'] == 0


# ---- F9: naming a run on the tool's own command line is not a use of the run -----------------------------------------
def test_the_storage_tools_own_command_line_is_not_a_reference():
    root = HERE.parents[1]
    target = '/nonexistent/zoetic-self-reference-check-7f3a'
    code = ("import sys; sys.path.insert(0, %r); import storage_maintenance as S; refs = S.live_references(); "
            "print(S.referenced(sys.argv[1], refs), S.referenced(%r, refs))") % (str(root), str(root))
    out = subprocess.run([sys.executable, '-B', '-c', code, target], capture_output=True, text=True, cwd=str(root))
    assert out.stdout.split() == ['False', 'True'], out.stdout + out.stderr      # own argv ignored; its working directory still counts


# ---- N1: queue state survives a shorter rewrite and old damaged files are still read ---------------------------------
def test_queue_state_is_written_whole_and_an_old_tail_is_tolerated(tmp_path):
    source = (TOOLS / 'queue_runner.py').read_text()
    assert 'STATE.write_text' not in source and source.count('write_state(state)') == 2
    block = source[source.index('def write_state(value):'):source.index('state = read_state() if STATE.exists() else')]
    space = {'STATE': tmp_path / 'q.state.json', 'json': json, 'os': os}; exec(block, space)
    space['write_state']({'next': 1, 'running': {'/a/long/run/path': {'job': 'x' * 200}}})
    space['write_state']({'next': 2, 'running': {}})
    assert json.loads((tmp_path / 'q.state.json').read_text()) == {'next': 2, 'running': {}} and space['read_state']() == {'next': 2, 'running': {}}
    (tmp_path / 'q.state.json').write_text('{"next": 4, "running": {}}path": {"job": "old tail"}}}')     # what v0.4.20 left on the data mount
    assert space['read_state']() == {'next': 4, 'running': {}}


# ---- N3: review video time ---------------------------------------------------------------------------------------------
def test_frames_inside_an_action_are_shown_for_their_full_simulated_time():
    import render_review_video as V
    rows = [{'action_id': 'a', 'sim_time_s': 0.}, {'action_id': 'a', 'sim_time_s': 1.}, {'action_id': 'a', 'sim_time_s': 2.},
            {'action_id': 'b', 'sim_time_s': 9.}, {'action_id': 'b', 'sim_time_s': 9.04}]
    holds = V.hold_seconds(rows)
    assert holds == [1., 1., V.BETWEEN_ACTIONS_S, pytest.approx(.04), V.BETWEEN_ACTIONS_S]      # v0.4.20 gave 0.5, 0.5, 0.1, ...
    gate = (TOOLS / 'delete_motion_frames.py').read_text()
    assert "duration_matches_timeline" in gate and gate.index('duration_matches_timeline') < gate.index('shutil.rmtree(mf)')

"""Experience records (tools/experience_records.py): offline, no simulator, no model."""
import builtins
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import experience_records as R

ALLOWED = 100


def packet(run, name, sequence, ticks_used):
    folder = run / 'public' / 'observations' / name; folder.mkdir(parents=True)
    arm = {'pose_xyz_xyzw': [0.1, 0.2, 0.8 + ticks_used / 1000, 0, 0, 0, 1], 'gripper_finger_qpos': [0.05, 0.05], 'gripper_command_target': 'open'}
    data = {'observation_id': name, 'sequence': sequence, 'simulation_seconds': ticks_used * 0.04, 'remaining_native_control_ticks': ALLOWED - ticks_used,
            'proprioception': {'end_effectors': {'left': arm}}, 'cameras': {'head': {'files': {'rgb': {'path': f'/observations/{name}/head/rgb.jpg'}}}}}
    (folder / 'packet.json').write_text(json.dumps(data))


def receipt(run, number, action, ticks, total, status='reached', code=None):
    state = lambda z, f: {'left': {'pose_xyz_xyzw': [0.1, 0.2, z, 0, 0, 0, 1], 'gripper_finger_qpos': [f, f]}}
    data = {'action': action, 'action_id': f'action-{number}', 'target_arms': ['left'], 'native_actions': ticks, 'sim_steps_total': total * 10,
            'execution_status': status, 'failure_code': code, 'motion_strategy': 'line' if action == 'move_pose' else None,
            'before': state(0.80, 0.05), 'after': state(0.86, 0.002), 'arms': {'left': {'pose_error': {'translation_m': 0.001}}},
            'control_trace': {'path': f'controller/action-{number:04d}.json'}}
    (run / 'receipts' / f'action-{number:04d}.json').write_text(json.dumps(data))


def make_run(tmp_path):
    run = tmp_path / 'toy_task' / 'formal-test'
    for folder in ('public/history', 'receipts', 'program-runs/p1', 'ledger'): (run / folder).mkdir(parents=True)
    (run / 'config.json').write_text(json.dumps({'task': 'toy_task', 'layout_id': 7, 'robot': 'b601', 'policy_model': 'm', 'harness_release': '0.4.26'}))
    (run / 'task-instruction.json').write_text(json.dumps({'instruction': 'Put the cube in the box.'}))
    (run / 'trial-report.json').write_text(json.dumps({'offline_evaluation': {'success': True}}))
    (run / 'private-offline-evaluation.json').write_text(json.dumps({'success': True}))
    packet(run, 'obs-a', 0, 0); packet(run, 'obs-b', 1, 25); packet(run, 'obs-c', 2, 25); packet(run, 'obs-d', 3, 40)
    receipt(run, 1, 'set_gripper', 10, 10, 'not_reached', 'gripper_stalled_before_target'); receipt(run, 2, 'move_pose', 15, 25); receipt(run, 3, 'move_pose', 15, 40)
    report = lambda **k: {'observation': 'cube on table', 'judgement': 'graspable', 'uncertainty': 'contact unknown', 'needed_information': 'fresh image',
                          'next_action': 'grasp and lift', 'verification': 'cube leaves the table', 'previous_result': 'none', **k}
    grasp = {'name': 'grasp_and_verify', 'arguments': {'arm': 'left'}, 'result': {'grip_state': 'holding', 'lift_achieved_m': 0.06, 'observation_id': 'obs-b'}}
    look = {'name': 'observe', 'arguments': {'views': ['head']}, 'result': {'packet': {'observation_id': 'obs-c'}}}
    program = {'name': 'run_program', 'arguments': {'source': 'call(...)'}, 'result': {'program_id': 'p1', 'termination': 'completed', 'observation_id': 'obs-d'}}
    (run / 'public/history/round-0000.json').write_text(json.dumps({'round': 0, 'report': report(), 'tool_results': [grasp, look]}))
    (run / 'public/history/round-0001.json').write_text(json.dumps({'round': 1, 'report': report(previous_result='lifted 60 mm', next_action='carry'), 'tool_results': [program]}))
    (run / 'program-runs/p1/record.json').write_text(json.dumps({'calls': [
        {'name': 'carry_to', 'arguments': {'arm': 'left'}, 'result': {'reached': True, 'remaining_m': 0.001, 'observation_id': 'obs-d'}}]}))
    (run / 'ledger/round-0000.json').write_text(json.dumps({'tokens': {'requests': 3, 'input_tokens': 1000}, 'commands': [{}, {}]}))
    return run


def test_one_record_per_round_with_the_eight_parts(tmp_path):
    records, summary = R.build(make_run(tmp_path))
    assert summary == {'rounds': 2, 'receipts': 3, 'receipts_not_linked': 0}
    first, second = records
    for part in ('situation', 'task', 'subtask', 'target_state', 'constraints', 'motion', 'execution', 'effect'): assert part in first
    assert first['situation']['observation_id'] == 'obs-a' and first['situation']['control_steps_left'] == ALLOWED
    assert first['task']['sentence'] == 'Put the cube in the box.'
    assert first['subtask']['model_next_action'] == 'grasp and lift' and first['subtask']['kinds_from_tools'] == ['夹取', '观察']
    assert [m['action'] for m in first['motion']['actions']] == ['set_gripper', 'move_pose']        # linked through the control-step count
    assert first['execution']['calls'][0]['receipts'] == ['receipts/action-0001.json', 'receipts/action-0002.json']
    assert first['effect']['measured_on_the_spot'][0]['grip_state'] == 'holding' and first['effect']['observation_id'] == 'obs-c'
    assert first['effect']['model_next_round']['previous_result'] == 'lifted 60 mm'
    assert first['constraints']['blocks_reported'] == [] and first['unplaced']['cost']['requests'] == 3
    assert first['motion']['from'] == 'robot_recorded' and first['situation']['from'] == 'seen_by_model'


def test_program_calls_are_listed_before_the_program_and_carry_the_actions(tmp_path):
    second = R.build(make_run(tmp_path))[0][1]
    assert [(c['tool'], c['level']) for c in second['execution']['calls']] == [('carry_to', 'in_program'), ('run_program', 'top')]
    assert second['execution']['calls'][0]['receipts'] == ['receipts/action-0003.json'] and second['execution']['calls'][1]['receipts'] == []
    assert second['execution']['calls'][1]['program']['source'] == 'program-runs/p1/source.py'
    assert second['situation']['observation_id'] == 'obs-c'                                          # what the round before ended on


def test_what_was_not_recorded_is_a_gap_not_a_guess(tmp_path):
    records, _ = R.build(make_run(tmp_path))
    for record in records:
        assert record['target_state']['object'] is None and record['target_state']['now'] is None and record['effect']['self_verdict'] is None
        assert {'target_state.object', 'target_state.now', 'effect.self_verdict'} <= set(record['gaps'])
    assert 'effect.model_next_round' in records[1]['gaps'] and records[1]['effect']['model_next_round'] is None
    text = R.markdown(records, {'rounds': 2, 'receipts': 3, 'receipts_not_linked': 0})
    assert '空缺' in text and '不知道' in text and '一、什么情况下' in text and '八、这一次执行以后的效果' in text


def test_host_private_and_scoring_files_are_never_opened(tmp_path, monkeypatch):
    run = make_run(tmp_path); opened = []
    real_open = builtins.open
    original = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **k: (opened.append(str(self)), original(self, *a, **k))[1])
    monkeypatch.setattr(builtins, 'open', lambda path, *a, **k: (opened.append(str(path)), real_open(path, *a, **k))[1])
    R.build(run)
    inside = [str(Path(name).relative_to(run)) for name in opened if str(name).startswith(str(run))]
    assert inside and not any('private' in name or 'trial-report' in name for name in inside)
    with pytest.raises(PermissionError): R.read(run, 'trial-report.json')
    with pytest.raises(PermissionError): R.read(run, 'private-offline-evaluation.json')

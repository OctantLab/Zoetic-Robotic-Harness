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
    assert summary == {'rounds': 2, 'receipts': 3, 'receipts_not_linked': 0, 'receipts_joined_by_action_id': 0, 'receipts_joined_by_control_steps': 3,
                       'receipts_ending_after_their_call': [], 'records_needing_coordinate_review': 0}      # v0.4.32 added the last four
    first, second = records
    for part in ('situation', 'task', 'subtask', 'target_state', 'constraints', 'motion', 'execution', 'effect'): assert part in first
    assert first['situation']['observation_id'] == 'obs-a' and first['situation']['control_steps_left'] == ALLOWED
    assert first['situation']['robot']['left']['finger_sum_m'] == 0.1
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
        assert '--self-check-report' in record['gaps']['target_state.now']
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


def test_coordinates_are_left_out_unless_asked_for(tmp_path):
    run = make_run(tmp_path)
    history = run / 'public/history/round-0000.json'; data = json.loads(history.read_text())
    data['report']['observation'] = 'cube top near [0.1234, -0.2, 0.8] m; frame at z=0.7846 m; about 59 mm above the table'
    data['tool_results'].insert(0, {'name': 'move_pose', 'arguments': {'targets': {'left': {'position_m': [0.1, 0.2, 0.9]}}, 'speed': 0.5},
                                    'result': {'tool_result': {'status': 'submitted'}, 'action_result': {'result': {'execution_status': 'reached'}}}})
    history.write_text(json.dumps(data))
    plain, _ = R.build(run); kept, _ = R.build(run, keep_coordinates=True)
    text = json.dumps({k: plain[0][k] for k in ('situation', 'subtask', 'target_state', 'constraints', 'motion', 'execution', 'effect')}, ensure_ascii=False)
    assert '0.1234' not in text and '0.7846' not in text and '[0.1, 0.2' not in text and plain[0]['contains_scene_coordinates'] is False
    assert '59 mm above the table' in plain[0]['situation']['model_saw']                              # relative statements stay
    assert plain[0]['execution']['calls'][0]['arguments'] == {'targets': {'left': {'position_m': R.OMITTED}}, 'speed': 0.5}
    move = plain[0]['motion']['actions'][1]['per_arm']['left']
    assert move['start_pose_xyz_xyzw'] == R.OMITTED and move['moved_m'] == 0.06 and move['up_m'] == 0.06 and move['sideways_m'] == 0.0
    assert plain[0]['situation']['robot']['left']['finger_sum_m'] == 0.1                               # the robot's own reading stays
    assert kept[0]['contains_scene_coordinates'] is True and kept[0]['execution']['calls'][0]['arguments']['targets']['left']['position_m'] == [0.1, 0.2, 0.9]
    assert '位置略' in R.markdown(plain, {'rounds': 2, 'receipts': 3, 'receipts_not_linked': 0})
    assert plain[1]['execution']['calls'][1]['arguments'] == {'source': '（程序源码见 program-runs/p1/source.py）'}      # the program text is not copied
    assert kept[1]['execution']['calls'][1]['arguments'] == {'source': 'call(...)'}


def test_the_three_extra_report_fields_fill_the_gaps(tmp_path):
    run = make_run(tmp_path)
    for index, extra in ((0, {'target': 'red cube', 'target_state': 'on the table, upright', 'previous_step_check': 'none'}),
                         (1, {'target': 'red cube', 'target_state': 'held', 'previous_step_check': 'met; obs-c shows the cube off the table'})):
        path = run / f'public/history/round-{index:04d}.json'; data = json.loads(path.read_text()); data['report'].update(extra); path.write_text(json.dumps(data))
    first, second = R.build(run)[0]
    assert first['target_state']['object'] == 'red cube' and first['target_state']['now'] == 'on the table, upright'
    assert first['effect']['self_verdict'] == 'met; obs-c shows the cube off the table'                # said in the round after
    assert not {'target_state.object', 'target_state.now', 'effect.self_verdict'} & set(first['gaps'])
    assert second['effect']['self_verdict'] is None and second['gaps']['effect.self_verdict'].startswith('不知道')
    text = R.markdown([first, second], {'rounds': 2, 'receipts': 3, 'receipts_not_linked': 0})
    assert '目标物：red cube' in text and 'met; obs-c shows the cube off the table' in text


def test_write_puts_both_files_in_the_folder_and_can_be_repeated(tmp_path):
    run = make_run(tmp_path); out = run / 'experience-records'
    first = R.write(run, out); second = R.write(run, out)
    assert first == second == {'rounds': 2, 'receipts': 3, 'receipts_not_linked': 0, 'receipts_joined_by_action_id': 0, 'receipts_joined_by_control_steps': 3,
                               'receipts_ending_after_their_call': [], 'records_needing_coordinate_review': 0, 'coordinates_kept': False, 'schema': R.SCHEMA}
    assert len((out / 'records.jsonl').read_text().splitlines()) == 2 and (out / 'records.zh.md').read_text().startswith('# 经验记录')
    assert sorted(p.name for p in out.iterdir()) == ['records.jsonl', 'records.zh.md']                 # no temporary file left behind


def test_reply_format_and_system_text_change_only_with_the_switch(tmp_path):
    import formal_cli
    import types
    assert formal_cli.envelope({}) is formal_cli.ENVELOPE and formal_cli.envelope(None) is formal_cli.ENVELOPE
    on = formal_cli.envelope({'self_check_report': True}); report = on['properties']['report']
    assert report['required'][-3:] == ['target', 'target_state', 'previous_step_check'] and len(formal_cli.ENVELOPE['properties']['report']['required']) == 7
    assert set(report['properties']) == set(report['required']) and report['additionalProperties'] is False
    public = tmp_path / 'public'; (public / 'task').mkdir(parents=True); (public / 'task/mission.json').write_text(json.dumps({'task': 'put the coin in'}))
    packet = {'observation_id': 'obs-1', 'cameras': {'head': {'files': {'rgb': {'path': '/observations/obs-1/head/rgb.jpg'}}}}}
    publisher = types.SimpleNamespace(current=packet, public=public)
    profile = types.SimpleNamespace(manual=lambda name, toolset: 'MANUAL ' + name, get=lambda key, default=None: default)
    def system(config):
        tools = types.SimpleNamespace(profile=profile, toolset='classic', models_enabled=False, definitions=lambda: [{'name': 'observe'}],
                                      session=types.SimpleNamespace(config=dict({'task': 'deposit_coin'}, **config)))
        return formal_cli.policy_input(tmp_path, publisher, tools, 1, [], False, {'run_status': {'round': 1}, 'earlier_rounds': []}, None)[0]
    off, with_switch = system({}), system({'self_check_report': True})
    note = formal_cli.self_check_note()
    assert note not in off and 'previous_step_check' not in off
    assert with_switch == off.replace('\nReturn the JSON report', '\n' + note + '\nReturn the JSON report')
    assert note == ('The report has three more fields. target: The object or place this step acts on, in a few words. '
                    "target_state: Its state now, as far as this round's observation shows (where it is relative to the robot or to other objects, held or not, "
                    'upright or not). Write unknown for what you cannot tell. previous_step_check: Whether the verification criterion you wrote last round was met: '
                    'met, partly, not_met or cannot_tell, followed by the observation or action IDs you base it on. Write none in the first round.')


def test_launcher_and_worker_carry_the_two_switches():
    here = Path(__file__).resolve().parent
    launcher = (here / 'launch_formal.py').read_text(); worker = (here / 'formal_worker.py').read_text()
    assert "config['self_check_report']=not args.no_self_check_report;config['experience_records']=not args.no_experience_records" in launcher
    assert "'--self-check-report',action='store_true'" in launcher and "'--no-experience-records',action='store_true'" in launcher
    assert "'--no-self-check-report',action='store_true'" in launcher                     # default on since v0.4.30 (user 2026-11-15)
    assert "--self-check-report and --no-self-check-report were both given" in launcher
    assert "if cfg_now.get('experience_records',True):" in worker and "experience_records.write(run,run/'experience-records')" in worker

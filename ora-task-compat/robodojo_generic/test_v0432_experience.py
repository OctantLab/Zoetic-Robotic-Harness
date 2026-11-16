"""v0.4.32 fixes to the experience tools after the v0.4.31 review (Codex, 2026-11-15: F02, F03, F04, F06, receipt join).

Offline: no simulator, no model. Each test first builds the case the review described, then pins the fixed behaviour.
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import experience_cards as C
import experience_extract as X
import experience_library as L
import experience_records as R
from test_experience_records import make_run


def edit_round(run, number, change):
    path = run / f'public/history/round-{number:04d}.json'; data = json.loads(path.read_text()); change(data); path.write_text(json.dumps(data))


def model_text(record):
    return json.dumps({k: record[k] for k in ('situation', 'subtask', 'target_state', 'constraints', 'motion', 'execution', 'effect')}, ensure_ascii=False)


# --- F02 coordinates in free text and in dict fields -------------------------------------------------------------------
def test_natural_language_and_field_coordinates_are_left_out(tmp_path):
    run = make_run(tmp_path)
    def change(data):
        data['report']['observation'] = ('table z approximately 0.7655 m; slot rim z approximately 0.877 m. slot y near -0.188 m; '
                                         'coin at (0.1, 0.2, 0.3); list [1.2e-1, 3e-2]; pixel u=320 v=240; 0.12, -0.23, 0.84; 高度z约0.77米; '
                                         'about 59 mm above the table, fingers 4 mm apart')
        data['report']['uncertainty'] = 'x/y of about 0.1 / 0.2 m'
        data['tool_results'].insert(0, {'name': 'move_pose', 'arguments': {'position': {'x': 0.1234, 'y': -0.2345, 'z': 0.8456}, 'pixel_uv': [320, 240],
                                                                             'support_surface_z_m': 0.7655, 'point_ids': ['a', 'b'], 'lift_m': 0.03,
                                                                             'joint_positions': [0.1, 0.2, 0.3]}, 'result': {}})
    edit_round(run, 0, change)
    record = R.build(run)[0][0]; text = model_text(record)
    for number in ('0.7655', '0.877', '0.188', '0.1234', '0.2345', '0.8456', '320', '240', '1.2e-1', '0.84', '0.77'):
        assert number not in text, number
    assert '59 mm above the table' in record['situation']['model_saw'] and 'fingers 4 mm apart' in record['situation']['model_saw']
    args = record['execution']['calls'][0]['arguments']
    assert args['position'] == args['pixel_uv'] == args['support_surface_z_m'] == R.OMITTED
    assert args['point_ids'] == ['a', 'b'] and args['lift_m'] == 0.03 and args['joint_positions'] == [0.1, 0.2, 0.3]   # names, relative, robot's own
    assert record['situation']['robot']['left']['finger_sum_m'] == 0.1 and record['situation']['control_steps_left'] == 100
    assert record['coordinate_scrub'] == 'scrubbed' and record['contains_scene_coordinates'] is False
    assert 'situation.model_saw' in record['coordinate_scrub_found']['removed'] and record['coordinate_scrub_found']['needs_review'] == []


def test_a_text_the_script_cannot_judge_is_marked_needs_review_not_clean(tmp_path):
    run = make_run(tmp_path)
    edit_round(run, 0, lambda d: d['report'].update(observation='slot center near 0.188; rim at 0.877 m'))
    records, summary = R.build(run); first = records[0]
    assert first['coordinate_scrub'] == 'needs_review' and first['contains_scene_coordinates'] is None      # not known, never False
    found = first['coordinate_scrub_found']['needs_review']
    assert {f['field'] for f in found} == {'situation.model_saw'} and not any(ch.isdigit() for f in found for ch in f['text'])
    assert summary['records_needing_coordinate_review'] == 1
    assert '待审（needs_review）：第 0 轮' in R.markdown(records, summary)
    assert records[1]['coordinate_scrub'] in ('clean', 'scrubbed') and records[1]['contains_scene_coordinates'] is False
    kept = R.build(run, keep_coordinates=True)[0][0]
    assert kept['coordinate_scrub'] == 'not_applied' and kept['contains_scene_coordinates'] is True


def test_the_shared_pattern_catches_the_review_examples_and_leaves_robot_readings():
    for text in ('table z approximately 0.7655 m', 'slot y near -0.188 m', 'at (0.1, 0.2, 0.3)', 'z=1.2e-1', 'u 320', 'z-coordinate of 0.77'):
        assert L.COORDINATES.search(text), text
    for text in ('finger opening 0.004 m', 'joint 6 at 1.2 rad', '12 control steps left', 'round 3 of 14', 'lifted 60 mm', 'harness v0.4.31'):
        assert not L.COORDINATES.search(text), text


# --- F03 program text whatever the outcome ----------------------------------------------------------------------------
def test_program_text_is_left_out_even_when_the_call_was_refused(tmp_path):
    run = make_run(tmp_path)
    edit_round(run, 0, lambda d: d.update(tool_results=[
        {'name': 'run_program', 'arguments': {'purpose': 'try', 'source': 'for i in range(3):\n    print(i)'},
         'result': {'success': False, 'code': 'tool_refused', 'reason': 'source too long'}},
        {'name': 'compute', 'arguments': {'expressions': 'd = np.linalg.norm(a - b)', 'bindings': [{'name': 'a', 'value': [0.1, 0.2, 0.3]}, {'name': 'b', 'value': 0.4}]},
         'result': {'d': 0.1}}]))
    record = R.build(run)[0][0]; program, compute = record['execution']['calls']
    assert 'range(3)' not in model_text(record) and 'linalg' not in model_text(record) and '0.4' not in json.dumps(compute['arguments'])
    assert program['arguments'] == {'purpose': 'try', 'source': '（程序文字见 public/history/round-0000.json tool_results[0].arguments.source）'}
    assert program['code_left_out'] == ['source'] and program['result_brief']['reason'] == 'source too long'           # the failure reason stays
    assert compute['arguments']['expressions'].startswith('（程序文字见') and compute['arguments']['bindings'] == [{'name': 'a', 'value': R.OMITTED}, {'name': 'b', 'value': R.OMITTED}]
    accepted = R.build(make_run(tmp_path / 'b'))[0][1]['execution']['calls'][1]
    assert accepted['arguments'] == {'source': '（程序源码见 program-runs/p1/source.py）'}                                # accepted program: as before
    assert R.build(run, keep_coordinates=True)[0][0]['execution']['calls'][0]['arguments']['source'].startswith('for i')


# --- F04 every rendered field of a card -------------------------------------------------------------------------------
def records():
    return {rid: {'record_id': rid, 'subtask': {'kinds_from_tools': ['夹取']}, 'coordinate_scrub': 'scrubbed'} for rid in ('t/run-a/round-0001', 't/run-a/round-0002', 't/run-b/round-0001')}


def card(**changes):
    item = {'en': 'In these records the fingers were closed in short moves.', 'zh': '这些记录里夹爪分几次合上。', 'evidence': ['t/run-a/round-0001'], 'seen_in': 1, 'out_of': 3}
    item.update(changes.pop('item', {}))
    base = {'schema': C.SCHEMA, 'kind': 'grasp', 'title_en': 'close on an object', 'title_zh': '合上夹爪', 'status': 'candidate', 'records': 3, 'task_runs': 2,
            'sections': {'how_executed': [item]}}
    base.update(changes)
    return base


def test_card_title_chinese_text_and_header_counts_are_checked():
    assert C.check(card(), records()) == []
    assert any('title: coordinates in the en text' in p for p in C.check(card(title_en='Move to [0.12, -0.23, 0.84]'), records()))
    assert any('title: coordinates in the zh text' in p for p in C.check(card(title_zh='移到 z 约 0.77 米'), records()))
    assert any('advice' in p and 'zh text' in p for p in C.check(card(title_zh='最好先合上'), records()))
    assert any('advice' in p and 'zh text' in p for p in C.check(card(item={'zh': '必须先闭合夹爪，最好始终这样做'}), records()))
    assert any('coordinates in the en text' in p for p in C.check(card(item={'en': 'The slot was at y near -0.188 m.'}), records()))
    problems = C.check(card(records=999999, task_runs=888888), records())
    assert 'header records is 999999, counted 3' in problems and 'header task_runs is 888888, counted 2' in problems
    assert any('review note' in p for p in C.check(card(review={'note_zh': '坐标 z=0.77'}), records()))


def test_new_ways_header_and_chinese_advice_are_checked():
    way = {'kind': 'grasp', 'en': 'The fingers were closed twice.', 'zh': '应该合两次。', 'evidence': ['t/run-a/round-0002'], 'seen_in': 1, 'out_of': 3, 'nearest_on_card_en': 'none'}
    steps = lambda run: [{'en': 'Closed twice.', 'zh': '合两次。', 'evidence': [f'{run}/round-0001']}]
    new = {'schema': C.NEW_SCHEMA, 'records': 7, 'task_runs': 2, 'ways': [way], 'per_run': [{'run': r, 'steps': steps(r)} for r in ('t/run-a', 't/run-b')]}
    problems = C.check_new(new, records())
    assert 'header records is 7, counted 3' in problems and any('advice' in p and 'zh text' in p for p in problems)


# --- F06 unreadable JSON stops, nothing written; writes replace -------------------------------------------------------
def test_a_corrupt_candidate_file_stops_the_ingest_and_writes_nothing(tmp_path):
    library = tmp_path / 'library'; (library / 'batches/b').mkdir(parents=True); (library / 'batches/b/runs.json').write_text('[]')
    bad = tmp_path / 'c.json'; bad.write_text('[{"id":"bad"}]TRAILING')
    with pytest.raises(X.UnreadableFile, match='c.json'): L.ingest(tmp_path, library, 'b', [bad])
    with pytest.raises(X.UnreadableFile, match='not found'): L.ingest(tmp_path, library, 'b', [tmp_path / 'missing.json'])
    assert sorted(p.name for p in library.rglob('*') if p.is_file()) == ['runs.json']
    with pytest.raises(SystemExit, match='stopped, nothing written'):
        L.main(['ingest', '--library', str(library), '--outside-container', '--root', str(tmp_path), '--batch', 'b', '--candidates', str(bad)])
    good = tmp_path / 'ok.json'; good.write_text('[]')
    assert L.ingest(tmp_path, library, 'b', [good])['added'] == []                       # a missing library is still a new, empty one


def test_a_corrupt_library_is_not_overwritten(tmp_path):
    library = tmp_path / 'library'; (library / 'batches/b').mkdir(parents=True); (library / 'batches/b/runs.json').write_text('[]')
    (library / 'lessons.json').write_text('[{"id": "x"'); before = (library / 'lessons.json').read_bytes()
    good = tmp_path / 'ok.json'; good.write_text('[]')
    with pytest.raises(X.UnreadableFile, match='lessons.json'): L.ingest(tmp_path, library, 'b', [good])
    assert (library / 'lessons.json').read_bytes() == before and not (library / 'sources.json').exists()
    (library / 'lessons.json').write_text('{"not": "a list"}')
    with pytest.raises(X.UnreadableFile, match='expected a JSON list'): L.read_library(library)
    assert X.load(tmp_path / 'nothing-here.json', []) == []


def test_write_replaces_the_file_and_keeps_the_old_one_when_it_fails(tmp_path, monkeypatch):
    target = tmp_path / 'lessons.json'; X.write(target, '[1, 2, 3, 4, 5, 6, 7, 8]'); X.write(target, '[]')
    assert target.read_text() == '[]'                                                   # shorter content: no tail left behind
    def broken(*a): raise OSError('disk full')
    monkeypatch.setattr(os, 'replace', broken)
    with pytest.raises(OSError): X.write(target, '[9]')
    assert target.read_text() == '[]' and [p.name for p in tmp_path.iterdir()] == ['lessons.json']


# --- receipts joined by action_id; round numbers kept -----------------------------------------------------------------
def test_a_refused_zero_step_action_goes_to_its_own_call(tmp_path):
    run = make_run(tmp_path)
    edit_round(run, 0, lambda d: d['tool_results'].insert(1, {'name': 'move_pose', 'arguments': {}, 'result': {
        'action_result': {'action_id': 'action-2', 'result': {'execution_status': 'plan_rejected'}}, 'observation_id': 'obs-b'}}))
    receipt = json.loads((run / 'receipts/action-0002.json').read_text())
    receipt.update(native_actions=0, sim_steps_total=100, execution_status='plan_rejected'); (run / 'receipts/action-0002.json').write_text(json.dumps(receipt))
    records, summary = R.build(run); calls = records[0]['execution']['calls']
    assert [(c['tool'], c['receipts']) for c in calls] == [('grasp_and_verify', ['receipts/action-0001.json']), ('move_pose', ['receipts/action-0002.json']), ('observe', [])]
    assert calls[1]['receipts_joined_by'] == {'action_id': 1, 'control_steps': 0} and calls[0]['receipts_joined_by'] == {'action_id': 0, 'control_steps': 1}
    assert summary['receipts_joined_by_action_id'] == 1 and summary['receipts_not_linked'] == 0 and summary['receipts_ending_after_their_call'] == []


def test_an_id_join_that_disagrees_with_the_step_count_is_listed(tmp_path):
    run = make_run(tmp_path)
    edit_round(run, 0, lambda d: d['tool_results'][0]['result'].update(action_result={'action_id': 'action-3'}))      # names a later receipt
    summary = R.build(run)[1]
    assert summary['receipts_ending_after_their_call'] == [{'receipt': 'receipts/action-0003.json', 'call': 'round-0000.json tool_results[0]'}]


def test_round_numbers_come_from_the_file_names(tmp_path):
    run = make_run(tmp_path)
    (run / 'public/history/round-0001.json').rename(run / 'public/history/round-0003.json')
    (run / 'ledger/round-0003.json').write_text(json.dumps({'tokens': {'requests': 9}}))
    records = R.build(run)[0]
    assert [(r['record_id'].rsplit('/', 1)[1], r['situation']['round']) for r in records] == [('round-0000', 0), ('round-0003', 3)]
    assert records[1]['unplaced']['cost']['requests'] == 9 and records[1]['execution']['full_results_file'] == 'public/history/round-0003.json'
    assert '第 1 轮到第 2 轮没有历史文件' in records[1]['gaps']['history'] and 'history' not in records[0]['gaps']

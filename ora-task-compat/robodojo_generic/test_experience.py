"""Experience dataset builder (tools/experience_extract.py): offline tests, no simulator, no model."""
import builtins
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import experience_extract as X
import experience_library as L

MARK = 0.123456  # a scene position that must never reach a card


def action(status, code=None, state='completed', changed=True, ticks=12, arm='left', **more):
    inner = {'action': 'move_pose', 'execution_status': status, 'failure_code': code, 'state_changed': changed, 'native_actions': ticks,
             'physics_steps': ticks * 10, 'target_arms': [arm], 'motion_strategy': 'global',
             'before': {arm: {'pose_xyz_xyzw': [MARK, MARK, 1.0, 0, 0, 0, 1]}}, 'after': {arm: {'pose_xyz_xyzw': [MARK, 0.2, 1.0, 0, 0, 0, 1]}}}
    inner.update(more)
    return {'tool_result': {'status': 'submitted'}, 'action_result': {'state': state, 'result': inner}, 'observation_id': 'obs-0123456789abcdef'}


def move(result, arm='left'):
    return {'name': 'move_pose', 'arguments': {'targets': {arm: {'position_m': [MARK, MARK, 0.9]}}}, 'result': result}


def make_run(root, task, name, rounds, **config):
    run = root / task / name; (run / 'public' / 'history').mkdir(parents=True)
    base = {'task': task, 'layout_id': 3, 'robot': 'b601', 'model': 'gpt-6-astra', 'harness_release': '0.4.14', 'toolset': 'composite'}
    base.update(config)
    (run / 'config.json').write_text(json.dumps({k: v for k, v in base.items() if v is not None}))
    for index, results in enumerate(rounds):
        (run / 'public' / 'history' / f'round-{index:04d}.json').write_text(json.dumps(
            {'round': index, 'report': {'observation': f'object near [{MARK}, 0.2, 0.8]'}, 'tool_results': results}))
    (run / 'private-offline-evaluation.json').write_text(json.dumps({'progress': 1.0, 'secret': 'OFFLINE-SCORE'}))
    (run / 'private-tool-calls.jsonl').write_text('{"secret": "OFFLINE-SCORE"}\n')
    return run


def many(n, result_factory):
    return [[move(result_factory())] for _ in range(n)]


@pytest.fixture
def root(tmp_path):
    root = tmp_path / 'generic'
    stalled = lambda: action('not_reached', 'controller_stalled')
    make_run(root, 'deposit_coin', 'formal-aaaa0001', many(14, stalled) + many(14, lambda: action('reached')) + [[
        {'name': 'reach_map', 'arguments': {'arm': 'left', 'x_range_m': [MARK, MARK]}, 'result': {'refused': True, 'reason': '6 distinct reach_map queries already made since the last motion; act'}},
        {'name': 'observe', 'arguments': {}, 'result': {'skipped': True, 'reason': 'not executed: move_pose failed planning (ik_failed:move); nothing moved; re-plan'}},
        {'name': 'grasp_and_verify', 'arguments': {'arm': 'left'}, 'result': {'arm': 'left', 'grip_state': 'holding', 'finger_sum_m': 0.021, 'finger_qpos_m': [0.01, 0.011],
                                                                            'stages': [{'stage': 'close', 'physics_steps': 150}], 'thresholds_m': {'empty_below': 0.0018}}},
        {'name': 'run_program', 'arguments': {'source': f"call('move_pose', {{'position_m': [{MARK}, 0, 1]}})"},
         'result': {'termination': 'completed', 'tool_calls_made': 2, 'calls': [{'tool': 'move_pose', 'execution_status': 'reached'}, {'tool': 'grasp_and_verify', 'grip_state': 'empty'}],
                    'result': {'pose': [MARK, MARK, MARK]}}}]],
             privileged_scene_info=True, scene_truth_todos=True)
    make_run(root, 'push_T', 'smoke-bbbb0002', many(12, lambda: action('planner_failed', 'ik_failed:move', changed=False, ticks=0)) + many(10, lambda: action('reached')))
    make_run(root, 'push_T', 'formal-cccc0003', many(30, lambda: action('reached')), harness_release=None)           # before versions were recorded
    make_run(root, 'push_T', 'formal-dddd0004', many(30, lambda: action('reached')), harness_release='0.3.2')
    make_run(root, 'push_T', 'calibration-eeee0005', many(30, lambda: action('not_reached', 'controller_stalled')))  # scripted bench
    return root


def test_classify_outcomes():
    assert X.classify('move_pose', action('reached'))[0] == 'ok'
    assert X.classify('move_pose', action('planner_failed', 'ik_failed:move', changed=False))[:2] == ('no_motion', 'ik_failed:move')
    assert X.classify('move_pose', action('not_reached', 'controller_stalled'))[:2] == ('partial', 'controller_stalled')
    assert X.classify('move_pose', action('cancelled', 'cancelled_or_action_deadline', state='cancelled'))[0] == 'cancelled'
    assert X.classify('observe', {'skipped': True, 'reason': 'not executed: carry_to stopped before its target; re-plan'}) == \
        ('skipped', 'earlier_call_failed', {'after_tool': 'carry_to', 'after_code': 'stopped before its target'})
    assert X.classify('grasp_execute', {'success': False, 'error': 'tool_refused; ...', 'code': 'b601_grasp_clearance', 'field': 'candidate_id'})[:2] == ('refused', 'b601_grasp_clearance')
    assert X.classify('grasp_and_verify', {'grip_state': 'empty', 'finger_sum_m': .001})[:2] == ('empty', 'empty')
    assert X.classify('carry_to', {'reached': False, 'failed_step': {'failure_code': 'line_partial:no_valid_endpoint'}, 'steps': 3})[:2] == ('partial', 'line_partial:no_valid_endpoint')
    assert X.classify('run_program', {'termination': 'error', 'error': 'Traceback...\n  File "/runner.py", line 20\nKeyError: \'action_result\''})[:2] == ('program_error', "KeyError: 'action_result'")
    line = action('not_reached', 'line_partial:self_collision_path', line_motion={'path': 'requested', 'blocked': {'reason': 'self_collision_path', 'at_block': {'joint': 'joint4', 'q': [MARK, 1, 2]}}})
    assert X.classify('move_pose', line)[2]['blocked_joint'] == 'joint4'


def test_mask_removes_numbers_and_ids():
    text = X.mask(f'target [{MARK}, 0.2, 0.8] for action-0123456789abcdef is 0.031 m away')
    assert str(MARK) not in text and '0.031' not in text and 'action-0123' not in text


def test_private_files_are_never_opened(root, tmp_path, monkeypatch):
    opened = []
    real_open, real_bytes, real_text = builtins.open, Path.read_bytes, Path.read_text
    def guard(path): opened.append(str(path)); assert 'private' not in Path(str(path)).name, path
    monkeypatch.setattr(builtins, 'open', lambda path, *a, **k: (guard(path), real_open(path, *a, **k))[1])
    monkeypatch.setattr(Path, 'read_bytes', lambda self: (guard(self), real_bytes(self))[1])
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **k: (guard(self), real_text(self, *a, **k))[1])
    X.build(root, tmp_path / 'out', name='t')
    assert any('round-0000.json' in path for path in opened)
    with pytest.raises(PermissionError): X.public_file(root / 'push_T' / 'smoke-bbbb0002' / 'private-offline-evaluation.json')


def test_dataset_has_no_scene_coordinates_and_no_offline_score(root, tmp_path):
    manifest, cards, sources = X.build(root, tmp_path / 'out', name='t')
    folder = tmp_path / 'out' / 't'
    texts = [p.read_text() for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json', '.md')]
    texts.append(gzip.decompress((folder / 'events.jsonl.gz').read_bytes()).decode())
    assert all(str(MARK) not in text and 'OFFLINE-SCORE' not in text for text in texts)
    assert manifest['rules'] == X.RULES and manifest['schema'] == X.SCHEMA
    assert all(card['kind'] == 'method' and card['contains_scene_coordinates'] is False for card in cards)
    assert (folder / 'for-model' / 'INDEX.md').is_file() and len(list((folder / 'for-model').glob('*.md'))) == len(cards) + 1


def test_check_card_refuses_vectors():
    good = {'id': 'x', 'kind': 'method', 'data': {'n': 3, 'codes': {'a': 1}}, 'text_en': ['12 calls'], 'text_zh': []}
    X.check_card(good)
    with pytest.raises(ValueError): X.check_card(dict(good, data={'position_m': [0.1, 0.2, 0.9]}))
    with pytest.raises(ValueError): X.check_card(dict(good, text_en=['target [0.10, 0.20, 0.90]']))
    X.check_card(dict(good, kind='coordinates', data={'position_m': [0.1, 0.2, 0.9]}))


def test_which_runs_feed_the_cards(root, tmp_path):
    manifest, cards, sources = X.build(root, tmp_path / 'out', name='t', write_files=False)
    used = {s['ref']: s['used_for_cards'] for s in sources}
    assert used == {'deposit_coin/formal-aaaa0001': True, 'push_T/smoke-bbbb0002': True, 'push_T/formal-cccc0003': False,
                    'push_T/formal-dddd0004': True, 'push_T/calibration-eeee0005': False}
    _, _, later = X.build(root, tmp_path / 'out', name='t', since='0.4.0', write_files=False)
    assert {s['ref'] for s in later if s['used_for_cards']} == {'deposit_coin/formal-aaaa0001', 'push_T/smoke-bbbb0002'}
    _, _, scripted = X.build(root, tmp_path / 'out', name='t', drivers=('model', 'script'), write_files=False)
    assert {s['ref']: s['used_for_cards'] for s in scripted}['push_T/calibration-eeee0005'] is True
    modes = {s['ref']: s['information_mode'] for s in sources}
    assert modes['deposit_coin/formal-aaaa0001'] == 'sim_direct_read_plus_source' and modes['push_T/smoke-bbbb0002'] == 'sensor_only'


def test_cards_state_counts_and_sources(root, tmp_path):
    _, cards, _ = X.build(root, tmp_path / 'out', name='t', since='0.4.0', write_files=False)
    by_id = {card['id']: card for card in cards}
    # counted separately per kind of information mode; calls made inside a program are a line of their own
    direct, sensor = by_id['tool_use/b601/move_pose--direct-read'], by_id['tool_use/b601/move_pose--sensor-only']
    assert direct['data']['calls'] == 28 and direct['data']['codes'] == {'controller_stalled': 14} and direct['data']['in_program'] == {'calls': 1, 'outcomes': {'ok': 1}}
    assert sensor['data']['calls'] == 22 and sensor['data']['codes'] == {'ik_failed:move': 12} and sensor['data']['in_program']['calls'] == 0
    assert sensor['data']['robot_moved_by_code']['ik_failed:move'] == {'moved': 0, 'known': 12}
    assert direct['evidence']['source_runs'] == ['deposit_coin/formal-aaaa0001'] and sensor['evidence']['source_runs'] == ['push_T/smoke-bbbb0002']
    assert sensor['applies_to']['information_modes'] == ['sensor_only'] and sensor['level'] == 'action' and sensor['status'] == 'counted'
    assert sensor['evidence']['last_seen_release'] == '0.4.14'
    after = by_id['tool_use/b601/after-a-failed-move--direct-read']['data']
    assert after['controller_stalled']['n'] == 14 and after['controller_stalled']['later_move'] == 14
    assert after['controller_stalled']['next_move_ok'] == 1          # 13 times the next move stalled again, then one reached
    assert by_id['tool_use/b601/after-a-failed-move--sensor-only']['data']['ik_failed:move']['next_move_ok'] == 1
    assert by_id['robot_self/b601/arm-moves']['level'] == 'fact' and by_id['robot_self/b601/arm-moves']['applies_to']['information_modes'] is None
    assert by_id['robot_self/b601/arm-moves']['data']['executed'] == 51
    assert by_id['robot_self/b601/gripper']['data']['grasp_and_verify']['states'] == {'holding': 1}
    assert by_id['tool_use/b601/calls-in-one-reply--direct-read']['data'] == {'skipped': 1, 'skipped_after': [{'tool': 'move_pose', 'code': 'ik_failed:move', 'n': 1}],
                                                                'query_limit_refusals': 1}


def test_select_applies_the_three_rules():
    def card(id, category, robot='b601', kind='method', tools=(), runs=()):
        return {'id': id, 'category': category, 'kind': kind, 'contains_scene_coordinates': kind == 'coordinates',
                'applies_to': {'robot': robot, 'tools': list(tools)}, 'evidence': {'source_runs': list(runs)}}
    sources = {'t/a': {'task': 't', 'layout_id': 1}, 't/b': {'task': 't', 'layout_id': 2}, 'u/c': {'task': 'u', 'layout_id': 1}}
    cards = [card('tool', 'tool_use', tools=['move_pose']), card('arx', 'robot_self', robot='arx_x5'), card('truth', 'tool_use', tools=['scene_truth']),
             card('xyz', 'coordinates', kind='coordinates', runs=['t/b']), card('steps-ok', 'task_procedure', runs=['t/b']),
             card('steps-same-layout', 'task_procedure', runs=['t/a']), card('steps-other-task', 'task_procedure', runs=['u/c']),
             card('steps-unknown', 'task_procedure', runs=['gone/x'])]
    kept, held = X.select(cards, 'b601', 'sensor_only', task='t', layout_id=1, tools=['move_pose', 'observe'], sources=sources)
    assert [c['id'] for c in kept] == ['tool', 'steps-ok']
    assert {h['id']: h['reason'] for h in held} == {
        'arx': 'other robot', 'truth': 'its tools exist only in simulator-direct-read runs', 'xyz': 'scene coordinates are not given to a sensor-only run',
        'steps-same-layout': 'comes from the same layout', 'steps-other-task': 'comes from another task', 'steps-unknown': 'source runs unknown'}
    kept, _ = X.select(cards, 'b601', 'sim_direct_read', task='t', layout_id=1, sources=sources)
    assert 'xyz' in [c['id'] for c in kept] and 'truth' in [c['id'] for c in kept]


def test_same_sources_same_name(root, tmp_path):
    first, _, _ = X.build(root, tmp_path / 'a', write_files=False); second, _, _ = X.build(root, tmp_path / 'b', write_files=False)
    assert first['name'] == second['name'] and first['sources_sha256'] == second['sources_sha256']


# --- v2: the four defects found before any card reached a model, and the written lessons -------------------------------
def test_calls_before_a_tool_changed_are_left_out(tmp_path):
    root = tmp_path / 'generic'
    carry = lambda: {'name': 'carry_to', 'arguments': {'arm': 'left', 'position_m': [MARK, 0, 1]}, 'result': {'reached': True, 'steps': 2, 'remaining_m': 0.001}}
    make_run(root, 'push_T', 'formal-old00001', [[carry()] for _ in range(25)], harness_release='0.4.14')
    make_run(root, 'push_T', 'formal-new00002', [[carry()] for _ in range(21)], harness_release='0.4.24')
    _, cards, _ = X.build(root, tmp_path / 'out', name='t', write_files=False)
    item = {c['id']: c for c in cards}['tool_use/b601/carry_to--sensor-only']
    assert item['data']['calls'] == 21 and item['data']['left_out_older_format'] == 25 and item['evidence']['source_runs'] == ['push_T/formal-new00002']


def test_select_holds_back_other_mode_and_unapproved_lessons():
    base = {'category': 'tool_use', 'kind': 'method', 'contains_scene_coordinates': False, 'evidence': {'source_runs': []}}
    cards = [dict(base, id='sensor', applies_to={'robot': 'b601', 'tools': ['move_pose'], 'information_modes': ['sensor_only']}),
             dict(base, id='direct', applies_to={'robot': 'b601', 'tools': ['move_pose'], 'information_modes': list(X.MODE_GROUPS['direct_read'])}),
             dict(base, id='truth', applies_to={'robot': 'b601', 'tools': ['scene_truth'], 'information_modes': None}),
             dict(base, id='draft', origin='lesson', status='recurring', applies_to={'robot': 'b601', 'tools': [], 'information_modes': ['sensor_only']}),
             dict(base, id='agreed', origin='lesson', status='approved', applies_to={'robot': 'b601', 'tools': [], 'information_modes': ['sensor_only']})]
    kept, held = X.select(cards, 'b601', 'sensor_only')                      # no tool list given: direct-read tools still held back
    assert [c['id'] for c in kept] == ['sensor', 'agreed']
    assert {h['id']: h['reason'] for h in held} == {'direct': 'counted over runs of another information mode', 'truth': 'its tools exist only in simulator-direct-read runs',
                                                    'draft': 'lesson not approved for a model (status recurring)'}


def lesson(**change):
    item = {'id': 'general_planning/b601/look-after-each-move', 'level': 'plan', 'category': 'general_planning',
            'title_en': 'Look again after each placed object', 'title_zh': '每放好一个就再看一次',
            'when_en': 'Several objects have to be moved one after another.', 'when_zh': '要依次搬几个物体。',
            'do_en': 'Take a picture after each one before starting the next.', 'do_zh': '每搬完一个先拍一张再搬下一个。',
            'seen_en': 'The picture showed the object where it was put.', 'seen_zh': '画面里物体在放下的位置。',
            'scope': {'robot': 'b601', 'information_mode': 'sensor_only', 'task': None, 'tools': ['observe']},
            'evidence': [{'run': 'push_T/smoke-bbbb0002', 'round': 1}]}
    item.update(change); return item


def test_lesson_checks(root):
    sources = {s['ref']: {k: v for k, v in s.items() if not k.startswith('_')} for s in X.runs(root)}
    assert L.check_lesson(lesson(), sources, root) == ([], ['category general_planning is proposed, not confirmed by the user'])
    bad = lambda **change: L.check_lesson(lesson(**change), sources, root)[0]
    assert any('scene coordinates' in e for e in bad(do_en='Move to (0.12, -0.30, 0.85) first.'))
    assert any('scene coordinates' in e for e in bad(seen_zh='物体在 x=0.31 处'))
    assert any('round does not exist' in e for e in bad(evidence=[{'run': 'push_T/smoke-bbbb0002', 'round': 99}]))
    assert any('not in this library' in e for e in bad(evidence=[{'run': 'push_T/private-x', 'round': 0}]))
    assert any('another information mode' in e for e in bad(evidence=[{'run': 'deposit_coin/formal-aaaa0001', 'round': 0}]))
    assert any('without isolation' in e for e in bad(evidence=[{'run': 'push_T/calibration-eeee0005', 'round': 0}]))
    assert any('belongs to level' in e for e in bad(level='skill'))
    assert any('needs scope.task' in e for e in bad(id='task_procedure/b601/x', category='task_procedure'))
    assert any('cites other tasks' in e for e in bad(id='task_procedure/b601/x', category='task_procedure', scope={'robot': 'b601', 'information_mode': 'sensor_only', 'task': 'deposit_coin'}))
    errors, flags = L.check_lesson(lesson(do_en='Return the arms home because the score needs it.'), sources, root)
    assert errors == [] and 'scoring wording: score' in flags


def test_digest_ingest_export_only_public_and_only_approved(root, tmp_path, monkeypatch):
    library = tmp_path / 'library'; opened = []
    real_text = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **k: (opened.append(str(self)), real_text(self, *a, **k))[1])
    L.write_digests(root, library, 'b1', ['push_T/smoke-bbbb0002'])
    assert not any('private' in Path(path).name for path in opened)
    text = (library / 'batches' / 'b1' / 'digests' / 'push_T--smoke-bbbb0002.md').read_text()
    assert '## round 0' in text and 'no_motion [ik_failed:move]' in text and 'OFFLINE-SCORE' not in text
    candidates = tmp_path / 'c.json'
    X.write(candidates, json.dumps([lesson(), lesson(id='general_planning/b601/bad', do_en='Go to [0.1, 0.2, 0.9].')]))      # replace, never rewrite in place (FUSE)
    report = L.ingest(root, library, 'b1', [candidates])
    assert report['added'] == ['general_planning/b601/look-after-each-move'] and [r['id'] for r in report['refused']] == ['general_planning/b601/bad']
    lessons, _, sources = L.read_library(library)
    assert lessons['general_planning/b601/look-after-each-move']['status'] == 'candidate'
    assert '每放好一个就再看一次' in (library / 'batches' / 'b1' / 'summary.zh.md').read_text()
    # the same lesson seen in two more runs of another task: recurring, still not given to a model
    make_run(root, 'deposit_coin', 'formal-ffff0006', many(3, lambda: action('reached')), harness_release='0.4.24')
    make_run(root, 'deposit_coin', 'formal-ffff0007', many(3, lambda: action('reached')), harness_release='0.4.24')
    L.write_digests(root, library, 'b2', ['deposit_coin/formal-ffff0006', 'deposit_coin/formal-ffff0007'])
    X.write(candidates, json.dumps([lesson(evidence=[{'run': 'deposit_coin/formal-ffff0006', 'round': 0}, {'run': 'deposit_coin/formal-ffff0007', 'round': 2}])]))
    second = L.ingest(root, library, 'b2', [candidates])
    assert second['status_changes'] == [{'id': 'general_planning/b601/look-after-each-move', 'from': 'candidate', 'to': 'recurring'}]
    X.build(root, tmp_path / 'out', name='t')
    given = lambda **more: L.export(library, tmp_path / 'out' / 't', 'b601', 'sensor_only', 'push_T', 9, ['move_pose', 'observe'], tmp_path / 'served', **more)['given']
    assert 'general_planning/b601/look-after-each-move' not in given()
    assert 'general_planning/b601/look-after-each-move' in given(include_unapproved=True)          # preview for the user
    L.main(['decide', '--library', str(library), '--outside-container', '--id', 'general_planning/b601/look-after-each-move', '--status', 'approved', '--by', 'user'])
    record = L.export(library, tmp_path / 'out' / 't', 'b601', 'sensor_only', 'push_T', 9, ['move_pose', 'observe'], tmp_path / 'served')
    assert 'general_planning/b601/look-after-each-move' in record['given'] and 'tool_use/b601/move_pose--sensor-only' in record['given']
    assert not any(i.startswith('tool_use') and i.endswith('--direct-read') for i in record['given'])
    index = (tmp_path / 'served' / 'INDEX.md').read_text()
    assert '## Planning the task' in index and '## Using one tool' in index and str(MARK) not in index
    assert 'deposit_coin/formal-ffff0006' in record['source_task_runs']

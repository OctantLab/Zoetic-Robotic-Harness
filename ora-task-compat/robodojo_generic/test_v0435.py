"""v0.4.35 offline tests: fixes for the Codex review of v0.4.34 (2026-11-16, findings R01-R08).

Run: PYTHONPATH=$R/ORA:$R/work $R/ora-runtime/robodojo-runtime/env/bin/python -m pytest -q -p no:cacheprovider test_v0435.py
"""
import gzip
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tools'))
sys.path.insert(0, str(HERE.parents[1]/'ora-codex-cli'/'runtime'))


# ---- R01: a signed half turn keeps its direction ---------------------------------------------------------------------------
def _request(angle, axis='x', mode='axis_angle_delta'):
    return {'position': {'mode': 'hold_current'}, 'orientation': {'mode': mode, 'axis': axis, 'angle_deg': angle, 'frame': 'end_effector'}}


def test_half_turn_keeps_its_sign_and_smaller_angles_are_untouched():
    import signed_turn as st
    for asked, commanded in ((-180, -st.KEEP_DEG), (180., st.KEEP_DEG), (-179.6, -st.KEEP_DEG), (179.999, st.KEEP_DEG)):
        request = _request(asked); adjusted, note = st.keep_direction(request)
        assert adjusted['orientation']['angle_deg'] == commanded and note['requested_angle_deg'] == asked and note['commanded_angle_deg'] == commanded
        assert request['orientation']['angle_deg'] == asked                      # the caller's request is not changed in place
    for angle in (0, 45, -90, 179.0, -179.0, 181, -200):                         # beyond 180 stays as it is: ORA refuses it
        request = _request(angle); adjusted, note = st.keep_direction(request)
        assert adjusted is request and note is None
    other = {'position': {'mode': 'hold_current'}, 'orientation': {'mode': 'absolute_quaternion', 'orientation_xyzw': [0, 0, 0, 1]}}
    assert st.keep_direction(other) == (other, None) and st.keep_direction({'position_m': [0, 0, 0]})[1] is None


def test_the_compiled_path_turns_the_way_that_was_asked(tmp_path):
    pytest.importorskip('ora.agent.tools.runtime.move_pose'); np = pytest.importorskip('numpy')
    from scipy.spatial.transform import Rotation, Slerp
    import ora.agent.tools.runtime.move_pose as runtime
    import signed_turn as st
    before = runtime.compile_enhanced_move_pose; original = getattr(before, 'original', before)
    log = tmp_path/'adjustments.jsonl'
    try:
        runtime.compile_enhanced_move_pose = original
        wrapped = st.install(log); assert st.install(log) is wrapped              # installing twice wraps once
        rng = np.random.default_rng(7); wrong_before = 0
        for n in range(120):
            start = Rotation.random(random_state=rng); pose = [.3, 0., .9, *start.as_quat()]
            for axis, index in (('x', 0), ('y', 1)):
                for asked in (-180., 180.):
                    def first_tenth(compiler):
                        target = compiler(_request(asked, axis), current_pose_xyz_xyzw=pose, controlled_point='end_effector')['target_pose_xyz_xyzw'][3:]
                        step = Slerp([0, 1], Rotation.from_quat([start.as_quat(), target]))(.1)       # as line_motion.plan_line interpolates
                        return (start.inv()*step).as_rotvec()[index]
                    turned = first_tenth(runtime.compile_enhanced_move_pose)
                    assert turned*asked > 0 and abs(abs(np.degrees(turned)) - st.KEEP_DEG/10) < .01, (n, axis, asked, turned)
                    wrong_before += first_tenth(original)*asked < 0
        assert wrong_before > 60                                                  # without the fix the direction is a coin toss
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        assert len(rows) == 120*4 and {r['requested_angle_deg'] for r in rows} == {-180., 180.}
        with pytest.raises(ValueError): runtime.compile_enhanced_move_pose(_request(-190.), current_pose_xyz_xyzw=pose, controlled_point='end_effector')
    finally:
        runtime.compile_enhanced_move_pose = before


def test_the_tool_runtime_installs_it():
    assert "signed_turn.install(run / 'private-signed-turn-adjustments.jsonl')" in (HERE/'ora_tool_runtime.py').read_text()


# ---- R07: surface_pinch goes on after a press only when the arm was stopped on a complete plan ------------------------------
STOP_CODES = ('line_partial:self_collision_path', 'line_partial:inter_arm_collision_path', 'line_partial:no_valid_endpoint', 'line_partial:joint_jump',
              'line_partial:joint_branch_change', 'line_partial:no_solution', 'episode_terminal_during_execution', 'native_action_budget_exhausted', None)


def test_a_press_cut_short_by_the_planner_stops_the_sequence():
    import pinch_tools as pt
    for code in pt.PRESS_MAY_CONTINUE:
        assert pt.stage_allows_next('press_0', 'not_reached', code) and pt.stage_allows_next('press_1', 'not_reached', code, True)
    for code in STOP_CODES:
        assert not pt.stage_allows_next('press_0', 'not_reached', code), code
    assert not pt.stage_allows_next('press_0', 'not_reached', 'controller_stalled', False)     # stalled on a plan that was itself cut short
    assert not pt.stage_allows_next('near', 'not_reached', 'controller_stalled')
    names = ('open', 'above', 'near', 'press_0', 'press_1', 'close', 'lift')
    for code in STOP_CODES:                                                       # the case of the review: later stages all reached
        stages = [{'stage': n, 'execution_status': 'not_reached' if n == 'press_0' else 'reached', 'failure_code': code if n == 'press_0' else None} for n in names]
        assert not pt.completed_all(stages, 7), code


# ---- R02: a task run whose first model call failed still gets a ledger and its timing ---------------------------------------
def test_ledger_of_a_run_with_no_finished_round(tmp_path):
    import run_ledger
    run = tmp_path/'formal-first-call-failed'; (run/'public'/'history').mkdir(parents=True)
    (run/'config.json').write_text(json.dumps({'task': 'sweep_blocks'})); (run/'request.json').write_text('{}')
    session = run/'private-cli-audit'/'sess-1'; session.mkdir(parents=True)
    (session/'token_usage.json').write_text(json.dumps({'requests_attempted': 1})); (session/'call_timing.json').write_text('{"elapsed_seconds": 5}')
    index = run_ledger.build(run)
    assert (run/'ledger'/'index.json').is_file() and index['rounds'] == [] and len(index['model_calls_without_a_round']) == 1


def test_an_open_model_wait_is_closed_and_counted():
    import round_rules
    now = [100.]; clock = round_rules.PolicyClock('model', lambda: 0., now=lambda: now[0])
    assert clock.close_open_wait() is None
    clock.asked(); now[0] += 30.
    assert clock.close_open_wait() == (30., 30.) and clock.model_s == 30. and clock.close_open_wait() is None


def test_the_worker_writes_timing_on_the_error_path():
    source = (HERE/'formal_worker.py').read_text()
    error_path = source[source.index("report.setdefault('termination','run_error')"):source.index('    finally:\n        if recorder:recorder.close()')]
    for needed in ("for part in ('open_wait','timing','progress'):", "report['source_unchanged']=fingerprint(robot_id)==initial_fingerprint", "report['harness_checks_passed']=False"):
        assert needed in error_path, needed
    assert source.count("report.update(closing['timing']())") == 1 and "'experiment_completed_before_teardown':not report.get('error')" in source


# ---- R08: the exit code and the diagnostic are saved before the logs; a log that is too large does not hide them -------------
class _Audit:
    def __init__(self): self.events = []
    def record(self, kind, payload, context): self.events.append((kind, bytes(payload)))


def _exit(tmp_path, big, code=231):
    import native_codex as nc
    workspace = tmp_path/'workspace'; workspace.mkdir(); history = tmp_path/'history'; history.mkdir()
    (workspace/'cli-events.jsonl').write_bytes(b'x'*big); (workspace/'cli-stderr.txt').write_bytes(b'stderr text')
    (tmp_path/'bootstrap.log').write_bytes(b'native_cli_killed_by_signal 25\n')
    audit = _Audit(); skipped = nc.collect_exit(audit, 's1', code, workspace, tmp_path/'bootstrap.log', history, limit=1024)
    return audit, skipped, history


def test_a_log_over_the_limit_is_recorded_and_the_rest_is_kept(tmp_path):
    audit, skipped, history = _exit(tmp_path, 2000); kinds = [k for k, _ in audit.events]
    assert kinds[:2] == ['native_process_exit', 'native_bootstrap_error'] and b'killed_by_signal 25' in audit.events[1][1]
    assert 'native_cli-stderr_txt' in kinds and 'native_cli-events_jsonl' not in kinds and kinds[-1] == 'native_log_not_collected'
    assert skipped == [{'name': 'cli-events.jsonl', 'size_bytes': 2000, 'limit_bytes': 1024, 'reason': 'untrusted_output_not_regular_or_too_large'}]
    assert [p.name for p in history.iterdir()] == ['native-s1-cli-stderr.txt']


def test_logs_within_the_limit_are_collected_as_before(tmp_path):
    audit, skipped, history = _exit(tmp_path, 1024, code=0); kinds = [k for k, _ in audit.events]
    assert skipped == [] and kinds == ['native_process_exit', 'native_cli-events_jsonl', 'native_cli-stderr_txt']       # no diagnostic on exit 0
    assert sorted(p.name for p in history.iterdir()) == ['native-s1-cli-events.jsonl', 'native-s1-cli-stderr.txt']


def test_a_long_diagnostic_keeps_its_end_and_a_symlink_is_not_followed(tmp_path):
    import native_codex as nc
    workspace = tmp_path/'workspace'; workspace.mkdir()
    (tmp_path/'secret').write_text('host file'); (workspace/'runtime.trace').symlink_to(tmp_path/'secret')
    (tmp_path/'bootstrap.log').write_bytes(b'a'*5000 + b'native_cli_killed_by_signal 25\n')
    audit = _Audit(); skipped = nc.collect_exit(audit, 's1', 1, workspace, tmp_path/'bootstrap.log', None, limit=1024)
    assert audit.events[1][1].startswith(b'[only the last 1024 of 5031 bytes kept]') and audit.events[1][1].endswith(b'killed_by_signal 25\n')
    assert [s['name'] for s in skipped] == ['runtime.trace'] and all(b'host file' not in payload for _, payload in audit.events)
    source = Path(nc.__file__).read_text()
    assert source.index("collect_exit(audit, session, code, workspace, root / 'bootstrap.log'") < source.index("raise NativeError('native_cli_failed')")


# ---- R03: a length of the scene written as a range, in cm / mm / 米, or after a longer connective is marked for review ---------
REVIEW = ('Table height estimated near 0.75–0.76 m', 'table at 0.75-0.76 m', 'support height 0.75 to 0.76 m', 'height between 0.75 and 0.76 m',
          'table about 76 cm', 'table top at 765 mm', 'height of roughly 0.77 metres', '桌面高约 0.76 米', 'table 0.8 m high',
          'object 0.42 m in front of the robot base', 'Estimated support height is about 0.75–0.77 m', 'Lower the open left hand to 0.84 m',
          'broom held left at approximately 1.03 m', 'Carry vertically to 0.96 m', 'table height 0.765 m', 'rim at 0.8766 m')
ROBOT_OWN = ('finger opening 34 mm', 'joint 3 at 1.57 rad', '120 control steps', 'waited 4.8 s', 'lifted 30 mm', 'retreated 0.10 m', 'finger_sum 0.034 m',
             'finger opening 0.004 m', 'retreated 0.105 m', 'lifted the object by 0.035 m', 'gripper opening at 0.004 m', 'moved 0.53 m',
             'the arm moved 0.58 to 0.67 m')


@pytest.mark.parametrize('text', REVIEW)
def test_scene_lengths_are_not_called_clean(text):
    from experience_records import Scrub
    cleaner = Scrub(); cleaner.text(text, 'constraints.model_uncertainty')
    assert cleaner.state() == 'needs_review', text


@pytest.mark.parametrize('text', ROBOT_OWN)
def test_the_robots_own_readings_stay_clean(text):
    from experience_records import Scrub
    cleaner = Scrub(); assert cleaner.text(text, 'effect') == text and cleaner.state() == 'clean', text


# ---- R04: the review state of a record reaches the card material and the card check -----------------------------------------
def _record(rid, state, uncertain='none stated'):
    return {'record_id': rid, **({'coordinate_scrub': state} if state else {}), 'source': {'mode': 'sensors', 'single_run_memory': True, 'no_task_hints': False},
            'situation': {'control_steps_left': 10, 'model_saw': 'a table', 'model_on_previous_step': 'none'},
            'subtask': {'kinds_from_tools': ['夹取'], 'model_next_action': 'close', 'model_judgement': 'ok'}, 'task': {'sentence': 'pick'},
            'target_state': {'object': 'cup', 'now': 'on the table', 'wanted_after': 'held'}, 'constraints': {'model_uncertainty': uncertain},
            'execution': {'calls': []}, 'motion': {'actions': []}, 'effect': {'model_next_round': None, 'self_verdict': None}}


def test_review_state_reaches_the_material_and_holds_back_a_card():
    import experience_cards as cards
    records = {r['record_id']: r for r in (_record('t/run-a/round-0001', 'scrubbed'), _record('t/run-a/round-0002', 'needs_review', 'table height 0.765 m'),
                                           _record('t/run-a/round-0003', None))}
    assert cards.pending(records, records) == {'t/run-a/round-0002': 'needs_review', 't/run-a/round-0003': 'not_recorded'}
    text = cards.extract(records, 'grasp')
    assert '2 of them are pending position review' in text and text.count('PENDING REVIEW') == 2 and 'position review: scrubbed\n' in text
    def card(evidence, en='In these records the fingers were closed in several short moves.'):
        item = {'en': en, 'zh': '这些记录里夹爪分几次合上。', 'evidence': evidence, 'seen_in': len(evidence), 'out_of': 3}
        return {'schema': cards.SCHEMA, 'kind': 'grasp', 'title_en': 'close on an object', 'title_zh': '合上夹爪', 'status': 'candidate',
                'records': 3, 'task_runs': 1, 'sections': {'how_executed': [item]}}
    assert cards.check(card(['t/run-a/round-0001']), records) == []
    for rid, state in (('t/run-a/round-0002', 'needs_review'), ('t/run-a/round-0003', 'not_recorded')):
        problems = cards.check(card(['t/run-a/round-0001', rid]), records)
        assert any(f'pending review - cites {rid} (position review: {state})' in p for p in problems), problems
    assert any('pending review - a length or position' in p for p in cards.check(card(['t/run-a/round-0001'], 'The table height was read as 0.765 m before the first move.'), records))


# ---- R05: one reader for the remaining conditions of the original scoring ----------------------------------------------------
def _row(name, value=None, tick=None): return {'condition': f'{name} {{}}', **({} if value is None else {'last_value': value, 'last_tick_evaluated': tick or 10})}


def _evaluation(**parts): return {'original_reward': [0.], 'original_conditions_still_unmet': {'explained': parts}}


def test_each_part_of_the_scoring_structure_is_read_by_its_own_shape():
    import scoring_explained as se
    parsed = se.read(_evaluation(sequential_groups=[{'position': 0, 'conditions': [_row('a', 1.), _row('lone_half', .5)]}],
                                 triggered=[{'when': [_row('w', 1.)], 'then': [_row('t', 0.)], 'mode': 'x'}],
                                 at_the_end=[[_row('e', 0.), {'any_of': [_row('member_half', .5), {'all_of': [_row('p', 1.), _row('q', 0.)]}]}]],
                                 counters=[{'conditions': [_row('is_lift', 0.)], 'allowed': 0, 'counted': 3}]))
    held = {(e['where'], e['part'], e['condition']): e['held'] for e in parsed['entries']}
    assert parsed['available'] and parsed['errors'] == [] and parsed['counters_ok'] is False
    assert held[('sequential_groups', 'conditions', 'a')] is True and held[('sequential_groups', 'conditions', 'lone_half')] is False     # a lone condition needs 1
    assert held[('triggered', 'when', 'w')] is True and held[('triggered', 'then', 't')] is False
    assert held[('at_the_end', 'conditions', 'e')] is False and held[('at_the_end', 'conditions', 'member_half or (p and q)')] is True   # either-or member above 0
    nested = {'any_of': [{'all_of': [_row('p', 1.), _row('q', 1.)]}]}
    assert se.held(nested) is True and se.held({'any_of': [{'all_of': [_row('p', 1.), _row('q', 0.)]}]}) is False
    assert se.held({'any_of': [_row('never'), _row('no', 0.)]}) is None and se.held(_row('never')) is None                                  # not evaluated = not known


def test_an_old_result_is_marked_stale_and_a_missing_evaluation_is_not_known():
    import scoring_explained as se
    parsed = se.read(_evaluation(sequential_groups=[{'conditions': [_row('first', 0., 2334), _row('later', 0., 1972)]}]))
    # v0.4.43: a file that carries no counter part does not say there was no counter: not known (it read True until v0.4.42)
    assert [e['stale'] for e in parsed['entries']] == [False, True] and parsed['counters_ok'] is None
    for broken in (None, {}, {'original_conditions_still_unmet': {'explained': {'error': 'boom'}}}):
        assert se.read(broken)['available'] is False
    partly = se.read(_evaluation(sequential_groups=[{'conditions': [_row('a', 1.)]}], at_the_end_error='boom', triggered=[{'when': 'oops', 'then': []}]))
    assert partly['available'] and len(partly['errors']) == 2


def _table_run(tmp_path, evaluation):
    run = tmp_path/'formal-x'; (run/'public'/'history').mkdir(parents=True); (run/'ledger').mkdir()
    (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1})); (run/'trial-report.json').write_text('{}')
    if evaluation is not None: (run/'private-offline-evaluation.json').write_text(evaluation if isinstance(evaluation, str) else json.dumps(evaluation))
    return run


def test_the_table_says_not_known_instead_of_none(tmp_path):
    import comparison_table as ct
    for n, evaluation in enumerate((None, '{broken', {'original_reward': [0.]})):
        s = ct.row(_table_run(tmp_path/str(n), evaluation))['original_scoring']
        assert s['conditions_known'] is False and s['object_conditions_not_held'] is None and s['only_arms_home_missing'] is None
    rows = [ct.row(_table_run(tmp_path/'m', None))]; assert 'not known' in ct.markdown(rows)
    home = _row('all_robot_back_to_origin', 0.)
    s = ct.row(_table_run(tmp_path/'t', _evaluation(sequential_groups=[{'conditions': [_row('a', 1.), home]}], at_the_end=[[_row('end', 0.)]])))['original_scoring']
    assert s['object_conditions_not_held'] == ['end'] and s['arms_home_not_held'] is True and s['only_arms_home_missing'] is False
    s = ct.row(_table_run(tmp_path/'c', _evaluation(sequential_groups=[{'conditions': [home]}], counters=[{'conditions': [_row('is_lift', 0.)], 'allowed': 0, 'counted': 2}])))['original_scoring']
    assert s['object_conditions_not_held'] == [] and s['counters_ok'] is False and s['only_arms_home_missing'] is False      # a counter off its number: reward 0 anyway
    s = ct.row(_table_run(tmp_path/'h', _evaluation(sequential_groups=[{'conditions': [_row('lone_half', .5), home]}])))['original_scoring']
    assert s['object_conditions_not_held'] == ['lone_half']


# ---- R06: slow steady motion adds up; a lift far from the gripper is not "with the gripper" ---------------------------------
def _physics(tmp_path, rows):
    run = tmp_path/'formal-p'; run.mkdir(parents=True, exist_ok=True); (run/'config.json').write_text('{}')
    with gzip.open(run/'private-physics.jsonl.gz', 'wt') as handle:
        for step, (objects, tip, closing) in enumerate(rows):
            handle.write(json.dumps({'step': step, 'action_id': 'a', 'blocks': [{'label': k, 'position_m': v} for k, v in objects.items()],
                                     'robot': {'end_effectors': {'right': {'pose_xyz_xyzw': [*tip, 0, 0, 0, 1], 'gripper_command_target': 'close' if closing else 'open', 'gripper': .5}}}}) + '\n')
    return run


def test_slow_motion_adds_up_and_jitter_does_not(tmp_path):
    import spatial_measure as sm
    rows = [({'slow': [.0004*i, 0., .8], 'jitter': [.5 + (.0002 if i % 2 else -.0002), 0., .8], 'fast': [0., .002*i, .8]}, [1., 1., 1.], False) for i in range(251)]
    moved = sm.measure(_physics(tmp_path, rows))['objects_moved']
    assert abs(moved['slow']['path_elsewhere_m'] - .1) < .001 and moved['slow']['net_displacement_m'] == .1       # 0.4 mm per row: nothing at all until v0.4.34
    assert moved['jitter']['path_elsewhere_m'] == 0. and abs(moved['fast']['path_elsewhere_m'] - .5) < .001


def test_rose_with_the_gripper_needs_the_gripper_to_rise(tmp_path):
    import spatial_measure as sm
    still = [({'far': [1.4, 0., .8 + min(.018, .001*i)]}, [0., 0., .9], i > 0) for i in range(30)]
    summary = sm.measure(_physics(tmp_path/'still', still))['summary']
    assert summary['closes_after_which_an_object_rose'] == 1 and summary['closes_after_which_an_object_rose_with_the_gripper'] == 0
    lifted = [({'cup': [0., 0., .8 + min(.03, .002*i)]}, [0., 0., .82 + min(.03, .002*i)], i > 0) for i in range(30)]
    event = sm.measure(_physics(tmp_path/'lifted', lifted))['closing_events'][0]
    assert event['objects_that_rose_with_gripper_m'] == {'cup': .028} and event['nearest_object_rose_with_gripper']

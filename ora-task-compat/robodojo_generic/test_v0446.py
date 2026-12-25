"""v0.4.46: the fourteen findings of the Codex review of v0.4.45 (2026-11-17), one group of tests per finding.

01 admission proofs are checked for covering the selected robot      08 a receipt says which path the hand took
02 a slimmed run's ledger is not rebuilt over the existing one        09 a detour refused for the other arm names those links
03 the cost of a task run includes model calls without a round        10 calls inside programs are classified like direct calls
04 the interface self-test needs each required tool to succeed        11 what a program received is kept apart from what the model got
05 pass fields and exit code are settled after the closing checks     12 information mode and depth are separate settings
06 a failed first clock read does not leave the action channel taken  13 the archive lookup reads the right batch
07 the second reading does not see a moving object as still           14 test fixtures (test_v0443, test_formal)
"""
import copy, json, os, sys, types
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tools')); sys.path.insert(0, str(HERE.parents[1]))


# ---- 01 ----------------------------------------------------------------------------------------------------------------------
def _fingerprints(monkeypatch):
    import formal_cli
    shared = {f'/src/{n}.py': f'h{n}' for n in range(5)}; b601 = {'/b601/robot.urdf': 'u1', '/b601/mesh.stl': 'm1'}; arx = {'/arx/X5A.urdf': 'x1'}
    sets = {None: {**shared, **b601, **arx}, 'b601': {**shared, **b601}, 'arx_x5': {**shared, **arx}}
    monkeypatch.setattr(formal_cli, 'fingerprint', lambda robot=None: dict(sets[robot]))
    return formal_cli, sets


def test_a_proof_made_for_all_robots_is_valid_for_each_robot(monkeypatch):
    cli, sets = _fingerprints(monkeypatch)
    proof = {'passed': True, 'fingerprint': sets[None], 'fingerprint_scope': cli.fingerprint_scope(None)}
    assert proof['fingerprint_scope'] == {'format': 2, 'robot': 'all', 'files': 8}
    assert sets[None] != sets['b601'] != sets['arx_x5']                       # equality, the check until v0.4.45, could never hold
    assert cli.proof_covers(proof, 'b601') == (True, None) and cli.proof_covers(proof, 'arx_x5') == (True, None)


def test_a_proof_of_one_robot_is_refused_for_the_other(monkeypatch):
    cli, sets = _fingerprints(monkeypatch)
    arx = {'fingerprint': sets['arx_x5'], 'fingerprint_scope': cli.fingerprint_scope('arx_x5')}
    assert cli.proof_covers(arx, 'arx_x5') == (True, None)
    ok, why = cli.proof_covers(arx, 'b601'); assert ok is False and 'made for robot arx_x5' in why
    ok, why = cli.proof_covers({'fingerprint': sets['arx_x5']}, 'b601'); assert ok is False and '2 file(s) of robot b601 are not in the proof' in why


def test_a_changed_file_invalidates_the_robot_it_belongs_to_only(monkeypatch):
    cli, sets = _fingerprints(monkeypatch)
    old = {'fingerprint': {**sets[None], '/b601/robot.urdf': 'older'}}
    assert cli.proof_covers(old, 'b601')[0] is False and cli.proof_covers(old, 'arx_x5') == (True, None)
    assert cli.proof_covers({'fingerprint': {**sets[None], '/src/0.py': 'older'}}, 'arx_x5')[0] is False        # shared source: both
    assert cli.proof_covers({'fingerprint': {**sets[None], '/gone.py': 'x'}}, 'b601')[0] is False              # a file no longer in the set
    assert cli.proof_covers({}, 'b601')[0] is False and cli.proof_covers({'fingerprint': {}}, 'b601')[0] is False


def test_the_launcher_and_the_proof_writers_use_the_same_scope():
    launcher = (HERE/'launch_formal.py').read_text()
    assert "q['fingerprint']!=fingerprint()" not in launcher and launcher.count('admitted(json.loads(') == 1 and "admitted(models,'model proof" in launcher and "admitted(proof,'qualification" in launcher and 'proof_covers(q,args.robot)' in launcher
    for name in ('qualify_formal.py', 'qualify_models.py'): assert "'fingerprint_scope':fingerprint_scope(None)" in (HERE/name).read_text()
    assert "'boundary_fingerprint_sha256':initial_boundary" in (HERE/'qualify_formal.py').read_text()
    assert "fingerprint_scope={'format':2,'robot':robot_id or 'all'" in (HERE/'formal_worker.py').read_text()


def test_boundary_fingerprint_and_working_tree_provenance_decouple_robot_and_scene():
    import formal_cli
    bf = formal_cli.boundary_fingerprint()
    assert len(bf['boundary_fingerprint_sha256']) == 64
    files = bf['files']
    assert any(p.endswith('program_tools.py') for p in files)
    assert any(p.endswith('observation_reads.py') for p in files)
    assert any('ora-codex-cli/runtime/' in p for p in files)
    assert any('ora-agy-cli/runtime/' in p for p in files)
    assert not any('robot.urdf' in p or 'self_collision_guard.py' in p or 'composite_tools.py' in p or 'launch_formal.py' in p for p in files)

    prov = formal_cli._working_tree_provenance()
    assert set(['git_commit', 'git_branch', 'dirty', 'git_status_porcelain', 'working_tree_sha256']) <= set(prov)
    assert isinstance(prov['git_status_porcelain'], list) and len(prov['git_status_porcelain']) <= 200
    assert len(prov['working_tree_sha256']) == 64

    fp = formal_cli.fingerprint('b601')
    assert fp['working_tree_sha256'] == prov['working_tree_sha256']
    assert fp['boundary_fingerprint_sha256'] == bf['boundary_fingerprint_sha256']


# ---- 02, 03 ------------------------------------------------------------------------------------------------------------------
def _ledger_run(tmp_path):
    from test_ledger import _run
    return _run(tmp_path, with_full_tool_log=True)


def test_a_slimmed_run_keeps_its_ledger_and_the_command_leaves_with_3(tmp_path):
    import run_ledger as L, shutil, subprocess
    run = _ledger_run(tmp_path); first = L.build(run); before = (run/'ledger/index.json').read_bytes()
    assert first['totals']['requests'] == 2
    shutil.rmtree(run/'private-cli-audit'); (run/'slim-record.json').write_text(json.dumps([{'tier': 'lossless'}, {'tier': 'lean'}]))
    with pytest.raises(L.SourceMissing) as problem: L.build(run)
    assert 'existing ledger is kept' in str(problem.value) and 'tier lean' in str(problem.value)
    assert (run/'ledger/index.json').read_bytes() == before and sorted(p.name for p in run.iterdir() if p.name.startswith('ledger')) == ['ledger']
    done = subprocess.run([sys.executable, str(HERE.parent/'tools/run_ledger.py'), str(run)], capture_output=True, text=True)
    assert done.returncode == 3 and json.loads(done.stdout)['written'] is False and (run/'ledger/index.json').read_bytes() == before
    with pytest.raises(L.SourceMissing): L.build(run, tmp_path/'elsewhere')
    assert not (tmp_path/'elsewhere').exists()                                                  # another target is not written either
    summary = L.summary_from_call_records(run)
    # v0.4.50: this fixture's usage record has known_totals only (no per-request rows, no complete_by_field), so the sum is
    # a lower bound, not exact (test_v0450_s3.py)
    assert summary['totals']['requests'] == 2 and summary['request_detail'].startswith('unknown')
    assert summary['totals']['tokens_by_field']['input_tokens']['known_sum'] == 250 and summary['totals']['tokens_by_field']['input_tokens']['lower_bound'] is True
    assert summary['audit_source'] == {'complete': False, 'model_calls': 1, 'calls_without_audit_stream': 1, 'state': 'removed', 'how_to_restore': None,
                                       'slim_tier': 'lean', 'existing_ledger': True,
                                       'model_calls_started': 'unknown', 'audit_streams_in_run_folder': 0, 'model_calls_in_existing_ledger': 1}   # three fields of v0.4.50


def test_a_packed_audit_stream_is_named_with_the_way_to_restore_it(tmp_path):
    import run_ledger as L, shutil
    run = _ledger_run(tmp_path); shutil.rmtree(run/'private-cli-audit'); (run/'private-cli-audit.tar.zst').write_bytes(b'x')
    with pytest.raises(L.SourceMissing) as problem: L.build(run)
    assert 'packed' in str(problem.value) and 'zstd -dc' in str(problem.value) and not (run/'ledger').exists()


def test_a_build_that_fails_half_way_leaves_the_old_ledger(tmp_path, monkeypatch):
    import run_ledger as L
    run = _ledger_run(tmp_path); L.build(run); before = {p.name: p.read_bytes() for p in (run/'ledger').iterdir() if p.is_file()}
    monkeypatch.setattr(L, 'host_tool_log', lambda run, records: (_ for _ in ()).throw(OSError('disk')))
    with pytest.raises(OSError): L.build(run)
    assert {p.name: p.read_bytes() for p in (run/'ledger').iterdir() if p.is_file()} == before
    assert sorted(p.name for p in run.iterdir() if p.name.startswith('ledger')) == ['ledger']     # no building folder left behind


def test_model_calls_without_a_round_are_in_the_whole_run_cost(tmp_path):
    import run_ledger as L, comparison_table as ct
    from test_ledger import _audit
    run = _ledger_run(tmp_path)
    lost = {'input_tokens': 1000, 'cached_input_tokens': 0, 'output_tokens': 7, 'reasoning_tokens': 1, 'total_tokens': 1007}
    _audit(run, 'failed-call', [([], [], lost), ([], [], lost)], None, 2_000_000.)
    totals = L.build(run)['totals']; whole = totals['whole_task_run']
    assert totals['requests'] == 2 and totals['tokens']['input_tokens'] == 250 and totals['scope_of_the_fields_above'] == 'rounds that returned a reply'
    assert (whole['model_calls'], whole['model_calls_without_a_round'], whole['requests']) == (2, 1, 4) and whole['tokens']['input_tokens'] == 2250
    assert whole['tokens']['reasoning_tokens'] == 'unknown' and whole['tokens']['known_sum']['reasoning_tokens'] == 6      # unknown stays unknown, never 0
    (run/'trial-report.json').write_text('{}'); cost = ct.row(run)['cost']
    assert (cost['requests'], cost['input_tokens'], cost['scope']) == (4, 2250, 'whole task run')
    assert cost['returned_rounds_only'] == {'requests': 2, 'input_tokens': 250, 'output_tokens': 30} and cost['model_calls_without_a_round'] == 1


def test_an_older_ledger_says_that_its_cost_covers_the_returned_rounds_only(tmp_path):
    import run_ledger as L, comparison_table as ct
    from test_ledger import _audit
    run = _ledger_run(tmp_path); _audit(run, 'failed-call', [([], [], {'input_tokens': 1000, 'output_tokens': 7, 'total_tokens': 1007})], None, 2_000_000.)
    L.build(run); index = json.loads((run/'ledger/index.json').read_text()); del index['totals']['whole_task_run']
    L.put(run/'ledger/index.json', json.dumps(index)); (run/'trial-report.json').write_text('{}')
    cost = ct.row(run)['cost']
    assert cost['requests'] == 2 and cost['scope'].startswith('rounds that returned only') and cost['model_calls_without_a_round'] == 'listed apart in the ledger'


# ---- 04, 05 ------------------------------------------------------------------------------------------------------------------
GOOD = [{'name': 'observe', 'returned': True, 'success': True}, {'name': 'compute', 'returned': True, 'success': True},
        {'name': 'move_pose', 'returned': True, 'success': True, 'execution_status': 'reached'}, {'name': 'finish_episode', 'returned': True, 'success': True}]


def _smoke(change=None, finish=True, reason='policy_declaration'):
    import round_rules
    rows = copy.deepcopy(GOOD)
    if change: change(rows)
    return round_rules.smoke_checks(rows, finish, reason)


def test_the_self_test_passes_when_every_required_tool_succeeded():
    assert all(_smoke().values()) and len(_smoke()) == 6


@pytest.mark.parametrize('change,failed', [
    (lambda rows: rows[1].update(success=False), 'compute_returned_with_success'),                       # compute said success false
    (lambda rows: rows[1].update(returned=False, success=None), 'compute_returned_with_success'),          # compute raised
    (lambda rows: rows[3].update(returned=False), 'finish_episode_returned_with_success'),               # finish_episode failed
    (lambda rows: rows[2].update(execution_status='not_reached'), 'a_move_returned_with_success_and_its_own_result_says_reached'),
    (lambda rows: rows[2].update(success=False), 'a_move_returned_with_success_and_its_own_result_says_reached')])
def test_a_required_tool_that_was_called_and_failed_fails_the_self_test(change, failed):
    assert _smoke(change)[failed] is False


def test_a_reached_receipt_of_another_action_does_not_count_for_the_move():
    # until v0.4.45: "a move tool was called" and "some action reached" were two separate conditions
    rows = lambda r: (r[2].update(execution_status='not_reached'), r.append({'name': 'set_gripper', 'returned': True, 'success': True, 'execution_status': 'reached'}))
    assert _smoke(rows)['a_move_returned_with_success_and_its_own_result_says_reached'] is False


def test_the_declaration_must_be_written_and_must_be_what_stopped_the_run():
    assert _smoke(finish=False)['finish_declaration_written'] is False
    assert _smoke(reason='model_call_budget')['stopped_because_of_the_declaration'] is False


def test_execution_status_is_read_where_the_tool_put_it():
    import round_rules
    assert round_rules.execution_status({'result': {'execution_status': 'reached'}}) == 'reached'
    assert round_rules.execution_status({'execution_status': 'not_reached'}) == 'not_reached' and round_rules.execution_status({'accepted': True}) is None


def test_the_worker_settles_both_pass_fields_and_the_exit_code_after_the_closing_checks():
    text = (HERE/'formal_worker.py').read_text()
    scan = text.index("report['private_marker_test']=private_marker.scan(run)"); settle = text.index("report['passed']=bool(report.get('passed'));report['harness_checks_passed']=report['passed']")
    written = text.index("-report.json'),report)")
    assert scan < settle < written and "if not report['passed'] and code==0:code=2" in text[settle:written]
    assert "all(x in executed for x in ('observe','compute','finish_episode'))" not in text and 'round_rules.smoke_checks(tool_checks' in text


# ---- 06 ----------------------------------------------------------------------------------------------------------------------
def test_a_failed_first_clock_read_ends_the_action_and_frees_the_channel(tmp_path, monkeypatch):
    from test_v0421 import channel, action
    made = channel(tmp_path, monkeypatch, None); good = made.session.backend.physics_step; fail = {'on': True}
    def clock():
        if fail['on']: raise RuntimeError('physics clock not available')
        return good()
    made.session.backend.physics_step = clock; made.session.backend.hold = lambda arms, kind: None
    first = made.execute(action(1))
    assert first['state'] == 'failed' and first['terminal'] is True and first['executed_physics_steps'] == 'unknown'
    assert made.active is None and made.query('action-1')['terminal'] is True
    assert json.loads((tmp_path/'action-results/action-1.json').read_text())['state'] == 'failed'          # not left "queued"
    fail['on'] = False
    assert made.execute(action(2))['state'] == 'completed'                                                # the next action is accepted


# ---- 07 ----------------------------------------------------------------------------------------------------------------------
class _MovingParser:
    """The original stored-pose behaviour: is_not_moved compares with the pose stored at its previous evaluation and stores the new one."""
    def __init__(self, n): self.values = {}; self.env = None; self.pre_state = [{}]; self.position = 0.
    def initialize(self, env): self.env = env
    def _check_env_success(self, i): return self.env.success[i]
    def is_not_moved(self, args):
        before = self.pre_state[0].setdefault('box', {}).get('pose'); self.pre_state[0]['box']['pose'] = self.position
        return 1. if before is None or abs(self.position - before) < .002 else 0.
    def __getattr__(self, name):
        if name.startswith('__'): raise AttributeError(name)
        return lambda args: self.values.get(name, 0.)


def _moving(tmp_path, monkeypatch, positions, conditions):
    """One manager tick per position (the manager evaluates its first group on every tick), then the final reading."""
    import test_v0443
    from backend_isaac_scoring import OfflineEvaluation
    monkeypatch.setattr(test_v0443, '_Parser', _MovingParser)
    manager = test_v0443._manager()(1); env = types.SimpleNamespace(reward_manager=manager, take_action_cnt=[0], step_lim=100, success=[True])
    manager.env = env; manager.func_parser.env = env
    session = types.SimpleNamespace(environment=env, config={'task': 't'}, official_terminal=None, original_native_step_limit=1, _fault=lambda c: None,
                                    _persist_receipt=lambda r, **kw: r, output_root=tmp_path)
    manager.check(conditions); guard = OfflineEvaluation(session); manager.func_parser.values = {'all_robot_back_to_origin': 0}
    for position in positions: manager.func_parser.position = position; manager.step(); env.take_action_cnt[0] += 1
    return guard.finish(), manager, guard


STILL = [('is_not_moved', {}), ('all_robot_back_to_origin', {})]


def test_an_object_that_moved_on_the_last_step_is_not_read_as_still(tmp_path, monkeypatch):
    evaluation, manager, guard = _moving(tmp_path, monkeypatch, [0., 0., .010], STILL)             # 10 mm on the last step, threshold 2 mm
    sentence = evaluation['task_sentence_readout']
    assert evaluation['original_reward'] == [0.0] and sentence['held'] is False            # v0.4.44/45 read True here
    assert [c.split(' ')[0] for c in sentence['conditions_not_held']] == ['is_not_moved'] and sentence['not_known_because'] == []
    # the movement condition was not evaluated a second time: three ticks, three evaluations, and the stored pose is the manager's
    assert next(r for r in guard.seen.values() if r['registered'][0] == 'is_not_moved')['evaluations'] == 3
    assert manager.func_parser.pre_state == [{'box': {'pose': .010}}]


def test_an_object_at_rest_is_still_read_as_done_without_the_arms_home(tmp_path, monkeypatch):
    evaluation, _, _ = _moving(tmp_path, monkeypatch, [0., .010, .010, .010], STILL)
    assert evaluation['original_reward'] == [0.0] and evaluation['task_sentence_readout']['held'] is True


def test_a_movement_condition_the_manager_did_not_reach_on_the_last_tick_is_not_known(tmp_path, monkeypatch):
    # arms-home first: the manager stops there on every tick and never evaluates the movement condition
    evaluation, _, guard = _moving(tmp_path, monkeypatch, [0., 0., .010], [('all_robot_back_to_origin', {}), ('is_not_moved', {})])
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is None and sentence['conditions_not_held'] == [] and 'did not evaluate it on the last tick' in sentence['not_known_because'][0]
    assert not any(r['registered'][0] == 'is_not_moved' for r in guard.seen.values())                  # and this reading did not evaluate it either


def test_arms_home_as_one_side_of_an_either_or_gives_three_states(tmp_path):
    from test_v0443 import _evaluate, HOME
    either = lambda m: m.check([[HOME, ('in_box', {})], ('settled', {})])
    def read(name, values):
        folder = tmp_path/name; folder.mkdir()
        return _evaluate(folder, either, [values])[0]['task_sentence_readout']
    done = read('done', {'all_robot_back_to_origin': 0, 'in_box': 1, 'settled': 1})
    assert done['held'] is True and done['not_known_because'] == [] and done['other_parts_not_known'] == []
    # the either-or without its arms-home side cannot be said to fail: not known, and never listed as "not held"
    unknown = read('unknown', {'all_robot_back_to_origin': 0, 'in_box': 0, 'settled': 1})
    assert unknown['held'] is None and unknown['conditions_not_held'] == [] and any('other side of this either-or' in why for why in unknown['not_known_because'])
    # another condition definitely does not hold: "not held", and what could not be read is listed apart, not as its reason
    definite = read('definite', {'all_robot_back_to_origin': 1, 'in_box': 0, 'settled': 0})
    assert definite['held'] is False and [c.split(' ')[0] for c in definite['conditions_not_held']] == ['settled']
    assert definite['not_known_because'] == [] and any('other side of this either-or' in why for why in definite['other_parts_not_known'])


# ---- 08, 09 ------------------------------------------------------------------------------------------------------------------
def test_the_receipt_sentence_follows_the_path_that_was_taken():
    import line_motion as lm
    assert set(lm.HAND_PATH) == {'requested', 'turned_180', 'joint_space', 'wrist_detour', 'wrist_detour_partial', 'joint_goal'}
    # v0.4.50 (Codex review of v0.4.49, item 08): the sentences name the plan only; the measured distance is added apart
    for chosen in ('requested', 'turned_180'):
        assert lm.HAND_PATH[chosen] == ('straight_segment', 'planned as a straight segment between start and target')
    for chosen in ('joint_space', 'wrist_detour', 'wrist_detour_partial', 'joint_goal'):
        field, sentence = lm.HAND_PATH[chosen]
        assert field.startswith('joint_space') and 'was not planned to' in sentence and 'hand kept on the straight segment' not in sentence
    text = (HERE/'line_motion.py').read_text()
    assert "'hand_path': HAND_PATH[chosen][0], 'note': HAND_PATH[chosen][1] + '; robot-only screen, not a scene or held-object clearance check'" in text
    assert text.count("'note': 'hand kept on the straight segment") == 0


def test_a_detour_refused_for_the_other_arm_names_the_two_arms_links():
    import line_motion as lm
    between = {'status': 'inter_arm_collision', 'min_clearance_m': .002, 'limiting_links': {'left': 'link6', 'right': 'link2'}}
    refusal = {'status': 'inter_arm_collision', 'limiting_pair': ['link3', 'link5'], 'min_clearance_m': .020, 'inter_arm': between}   # 20 mm inside the arm, 2 mm between the arms
    limits = np.array([[-3., 3.]] * 6)
    kin = types.SimpleNamespace(limits=lambda arm: limits, measured_joints=lambda arm: np.zeros(6), self_model=lambda arm: None, other_arm=lambda arm: None,
                                path_screen=lambda arm, static_other_arm=True: ((lambda first, last: refusal), None), fk=lambda arm, q: [0., 0., 1.])
    session = types.SimpleNamespace(backend=types.SimpleNamespace(kinematics=lambda: kin, motion=types.SimpleNamespace(table_top_z_m=None)))
    plan = lm.plan_detour(session, 'left', None, goal_joints=[.5, .2, .1, .3, .4, .1])
    tried = plan['blocked']['tried']
    assert plan['complete'] is False and len(tried) == 17 and all(t['status'] == 'inter_arm_collision' for t in tried)
    assert all(t['pair'] == {'left': 'link6', 'right': 'link2'} and t['min_clearance_m'] == .002 for t in tried)      # was ['link3', 'link5']


# ---- 10 ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('line,outcome,code', [
    ({'tool': 'place_and_release', 'gripper_opened': True, 'retreated': True, 'stop_reason': 'reached_clearance'}, 'ok', 'reached_clearance'),
    ({'tool': 'place_and_release', 'gripper_opened': False, 'retreated': False, 'stop_reason': 'contact'}, 'partial', 'contact'),
    ({'tool': 'place_and_release', 'released': False}, 'partial', None),
    ({'tool': 'place_and_release', 'success': False, 'code': 'argument_out_of_range'}, 'refused', 'argument_out_of_range'),
    ({'tool': 'carry_to', 'success': False, 'code': 'argument_missing'}, 'refused', 'argument_missing'),
    ({'tool': 'move_pose', 'execution_status': 'reached'}, 'ok', None),
    ({'tool': 'move_pose', 'execution_status': 'not_reached', 'failure_code': 'controller_stalled'}, 'partial', 'controller_stalled'),
    ({'tool': 'move_pose', 'execution_status': 'plan_rejected'}, 'no_motion', 'plan_rejected'),
    ({'tool': 'move_pose', 'action_state': 'cancelled', 'execution_status': 'cancelled'}, 'cancelled', None),
    ({'tool': 'move_pose', 'action_state': 'failed', 'failure_code': 'action_rejected_or_execution_failed'}, 'failed', 'action_rejected_or_execution_failed'),
    ({'tool': 'grasp_and_verify', 'grip_state': 'holding'}, 'ok', 'holding'), ({'tool': 'grasp_and_verify', 'grip_state': 'empty'}, 'empty', 'empty'),
    ({'tool': 'carry_to', 'reached': False}, 'partial', 'not_reached'), ({'tool': 'observe', 'skipped': True}, 'skipped', 'earlier_call_failed'),
    ({'tool': 'observe'}, 'ok', None)])
def test_a_call_inside_a_program_is_classified_like_a_direct_call(line, outcome, code):
    import experience_extract as ex
    assert ex.nested_outcome(line) == (outcome, code)
    assert list(ex.nested({'calls': [line]})) == [(0, line['tool'], outcome, code)]


def test_the_direct_and_the_in_program_reading_of_a_placing_agree():
    import experience_extract as ex
    for opened in (True, False):
        full = {'gripper_opened': opened, 'retreated': opened, 'stop_reason': 'reached_clearance'}
        assert ex.classify('place_and_release', full)[0] == ex.nested_outcome({'tool': 'place_and_release', **full})[0] == ('ok' if opened else 'partial')


# ---- 11 ----------------------------------------------------------------------------------------------------------------------
def _program_run(tmp_path):
    run = tmp_path/'formal-p'; (run/'public/history').mkdir(parents=True); (run/'program-runs/prog1').mkdir(parents=True); (run/'receipts').mkdir()
    (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1, 'robot': 'b601'})); (run/'task-instruction.json').write_text(json.dumps({'instruction': 'stack'}))
    full = {'grip_state': 'holding', 'lift_requested_m': .1, 'lift_achieved_m': .0995, 'finger_sum_m': .0565, 'holding_estimate': True}
    (run/'program-runs/prog1/record.json').write_text(json.dumps({'calls': [{'name': 'observe', 'arguments': {}, 'result': {}},
                                                                             {'name': 'grasp_and_verify', 'arguments': {'arm': 'left'}, 'result': full}]}))
    (run/'public/history/round-0000.json').write_text(json.dumps({'round': 0, 'report': {'observation': 'o'}, 'tool_results': [
        {'name': 'run_program', 'arguments': {'source': 'x'}, 'result': {'program_id': 'prog1', 'termination': 'completed',
                                                                         'calls': [{'tool': 'observe'}, {'tool': 'grasp_and_verify', 'grip_state': 'holding'}]}},
        {'name': 'grasp_and_verify', 'arguments': {'arm': 'right'}, 'result': full}]}))
    # v0.4.50: a later round, so round 0's feedback was sent to the model (results of a last round with nothing after
    # them are no longer filed as given to the model; test_v0450_s3.py)
    (run/'public/history/round-0001.json').write_text(json.dumps({'round': 1, 'report': {'observation': 'o2'}, 'tool_results': []}))
    return run


def test_what_a_program_received_is_not_filed_as_seen_by_the_model(tmp_path):
    import experience_records as er
    records, _ = er.build(_program_run(tmp_path), keep_coordinates=True); record = records[0]
    inside = [c for c in record['execution']['calls'] if c['level'] == 'in_program']; top = [c for c in record['execution']['calls'] if c['level'] == 'top']
    assert [c['from'] for c in inside] == ['seen_by_program'] * 2 and [c['from'] for c in top] == ['seen_by_model'] * 2
    grasp = inside[1]
    assert grasp['model_received'] == {'grip_state': 'holding'} and grasp['result_brief']['lift_achieved_m'] == .0995       # the program had the numbers
    seen = record['effect']['measured_on_the_spot']
    in_program = next(m for m in seen if m['tool'] == 'grasp_and_verify' and m['level'] == 'in_program')
    assert in_program == {'tool': 'grasp_and_verify', 'level': 'in_program', 'grip_state': 'holding'}                       # the model's line only
    direct = next(m for m in seen if m['tool'] == 'grasp_and_verify' and m['level'] == 'top')
    assert direct['lift_achieved_m'] == .0995 and direct['finger_sum_m'] == .0565                                            # a direct call: the model got them
    apart = record['effect']['measured_inside_programs']
    assert apart['from'] == 'seen_by_program' and apart['items'] == [{'tool': 'grasp_and_verify', 'lift_requested_m': .1, 'lift_achieved_m': .0995, 'finger_sum_m': .0565, 'holding_estimate': True}] or \
        {k: v for k, v in apart['items'][0].items() if k in ('lift_achieved_m', 'finger_sum_m')} == {'lift_achieved_m': .0995, 'finger_sum_m': .0565}
    assert 'seen_by_program' in (HERE.parent/'tools/experience_records.py').read_text().split('Files read')[0]


def test_a_call_the_program_result_does_not_list_has_no_model_line(tmp_path):
    import experience_records as er
    run = _program_run(tmp_path); path = run/'public/history/round-0000.json'; data = json.loads(path.read_text())
    data['tool_results'][0]['result']['calls'] = [{'tool': 'grasp_and_verify', 'grip_state': 'holding'}]       # the result lists the last call only
    temporary = path.with_name(path.name + '.test-tmp'); temporary.write_text(json.dumps(data)); os.replace(temporary, path)     # not rewritten in place (item 14)
    records, _ = er.build(run, keep_coordinates=True)
    inside = [c for c in records[0]['execution']['calls'] if c['level'] == 'in_program']
    assert inside[0]['model_received'] is None and inside[1]['model_received'] == {'grip_state': 'holding'}


# ---- 12 ----------------------------------------------------------------------------------------------------------------------
MODES = {'sensors_only': {}, 'coordinates_open': {'privileged_scene_info': True}, 'full_information': {'privileged_scene_info': True, 'scene_truth_todos': True}}


def test_three_modes_with_and_without_depth_give_six_different_groups(tmp_path):
    import comparison_table as ct
    names = {}; rows = {}
    for mode, switches in MODES.items():
        for depth in (True, False):
            config = {'task': 't', 'layout_id': 1, 'model_backends': 'disabled', **switches, **({} if depth else {'depth_camera': False})}
            names[(mode, depth)] = ct.group(config); information = ct.information(config)
            assert (information['mode'], information['depth'], information['sam3_and_contact_graspnet']) == (mode, depth, False)
            run = tmp_path/f'{mode}-{depth}'; (run/'public/history').mkdir(parents=True); (run/'config.json').write_text(json.dumps(config)); (run/'trial-report.json').write_text('{}')
            row = ct.row(run); rows[(mode, depth)] = json.dumps([row['group'], row['information'], row['switches']], sort_keys=True)
    assert len(set(names.values())) == 6 and len(set(rows.values())) == 6
    assert names[('sensors_only', False)] == 'sensors only, depth off' and names[('coordinates_open', False)] == 'coordinates open, depth off'
    assert names[('full_information', False)] == 'full information, depth off' and names[('full_information', True)] == 'full information'
    assert json.loads(rows[('full_information', False)])[2]['scene_truth_todos'] is True and json.loads(rows[('coordinates_open', False)])[2]['scene_truth_todos'] is False


def test_the_replay_page_shows_mode_and_depth_and_no_forbidden_wording():
    text = (HERE.parent/'tools/run_replay.py').read_text()
    assert '信息模式：{mode_txt}；深度：{depth_txt}；SAM3 和 Contact-GraspNet：{sam}' in text and '真值' not in text


# ---- 13 ----------------------------------------------------------------------------------------------------------------------
def _archive(tmp_path, monkeypatch):
    import storage_maintenance as sm
    audit = tmp_path/'audit'; monkeypatch.setattr(sm, 'AUDIT', audit)
    run = tmp_path/'runs/formal-a'; (run/'private-observations/obs-1/head').mkdir(parents=True)
    old = run/'private-observations/obs-1/head/rgb.png'; new = old.with_suffix('.webp'); new.write_bytes(b'webp')
    batch = audit/'maintenance-20261116/convert'; batch.mkdir(parents=True); manifest = batch/'manifest-20261116T145049.jsonl'
    manifest.write_text(json.dumps({'path': str(tmp_path/'other.png'), 'action': 'converted', 'new_path': 'x'}) + '\n'
                        + json.dumps({'path': str(old), 'action': 'converted', 'new_path': str(new), 'pixel_sha256': 'abc'}) + '\n')
    (audit/'2026-11-02-maintenance/convert').mkdir(parents=True); (audit/'2026-11-02-maintenance/convert/manifest-20261102T000000.jsonl').write_text('')
    return sm, run, old, new, manifest


def test_a_file_converted_by_a_later_batch_is_found_from_the_run_s_own_record(tmp_path, monkeypatch):
    sm, run, old, new, manifest = _archive(tmp_path, monkeypatch)
    (run/'storage-finalize.json').write_text(json.dumps({'convert': {'manifest': str(manifest)}, 'frames': {'manifest': str(tmp_path/'missing.jsonl')}}))
    found = sm.resolve(str(old))
    assert found['exists'] is False and found['current'] == str(new) and found['current_exists'] is True
    assert found['steps'] == [{'step': 'lossless_convert', 'use': str(new), 'manifest': str(manifest), 'pixel_sha256': 'abc'}]
    assert found['searched'].startswith('the archive record of the task run') and found['manifests_read']['convert'] == 1      # its own manifest first


def test_without_a_record_every_batch_is_read_and_a_named_batch_is_the_only_one_read(tmp_path, monkeypatch):
    sm, run, old, new, manifest = _archive(tmp_path, monkeypatch)
    found = sm.resolve(str(old))
    assert found['current'] == str(new) and found['searched'].startswith('every batch')
    named = sm.resolve(str(old), '2026-11-02-maintenance')                    # the batch the lookup was fixed to until v0.4.45
    assert named['steps'] == [] and named['current_exists'] is False and 'named on the command line' in named['searched']
    assert sm.resolve(str(old), 'maintenance-20261116')['current'] == str(new)


# ---- 14 ----------------------------------------------------------------------------------------------------------------------
def test_the_fixtures_replace_the_evaluation_file_instead_of_rewriting_it():
    text = (HERE/'test_v0443.py').read_text()
    assert "temporary.write_text(json.dumps(evaluation)); os.replace(temporary, target)" in text
    assert "(run/'private-offline-evaluation.json').write_text(json.dumps(evaluation))" not in text
    assert 'def _session(clock,**extra):' in (HERE/'test_formal.py').read_text()

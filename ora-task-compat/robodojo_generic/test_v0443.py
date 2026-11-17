"""v0.4.43: the two points of the Codex review of 2026-11-17 that were still open.

R03: a word of the robot's own readings excuses a length only when it describes that length (same clause, nothing but
     filler words in between). R05: counters registered with trigger_query are written by the host and read by the
     reader; a file that does not carry a kind of counter says "not known", never "satisfied".
"""
import ast, copy, json, os, sys, types, typing
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))

# ---- R03 ---------------------------------------------------------------------------------------------------------------------
MIXED = ('Gripper open; table height 0.765 m.', 'Lift complete; table height 0.765 m.', 'Error cleared. Table at 0.765 m.',     # the three of the review
         'Gripper closed, object at 0.84 m', 'gripper at table height 0.765 m', 'error in bottle height 0.12 m', 'lifted 30 mm to 0.84 m',
         'finger opening 34 mm. Rim at 0.8766 m', '夹爪张开；桌面高度 0.765 米', 'gripper lowered to 0.84 m', 'Target1 lifts above 0.875 m')
OWN = ('finger opening 0.034 m', 'finger_sum 0.034 m', 'finger_sum: 0.034 m', 'gripper opening at 0.004 m', 'Lifted the egg by 0.035 m', 'retreated 0.105 m',
       'the arm moved 0.58 to 0.67 m', 'table reached. Finger opening 0.034 m', 'lift height 0.050 m', 'height error 0.004 m', 'Gripper open; lifted by 0.052 m',
       'The lift achieved 0.0994 m', 'fingers remained 0.0525 m apart', 'clears the top by at least 50 mm', 'the gripper descending 18 mm onto the table',
       '抬高 0.050 米', '夹爪开度约 0.030 米', 'The egg is 64 mm above the opening', 'joint 3 at 1.57 rad')


@pytest.mark.parametrize('text', MIXED)
def test_a_robot_word_in_another_clause_or_about_another_thing_does_not_excuse_a_scene_length(text):
    from experience_records import Scrub
    cleaner = Scrub(); cleaner.text(text, 'situation.model_saw')
    assert cleaner.state() == 'needs_review', text


@pytest.mark.parametrize('text', OWN)
def test_a_length_the_robot_word_describes_stays_clean(text):
    from experience_records import Scrub
    cleaner = Scrub(); assert cleaner.text(text, 'effect') == text and cleaner.state() == 'clean', text


def test_a_card_citing_the_mixed_sentence_is_held_back():
    import experience_cards as cards
    from test_v0435 import _record
    records = {'t/run-a/round-0001': _record('t/run-a/round-0001', 'scrubbed')}
    def card(en):
        item = {'en': en, 'zh': '这些记录里夹爪分几次合上。', 'evidence': ['t/run-a/round-0001'], 'seen_in': 1, 'out_of': 1}
        return {'schema': cards.SCHEMA, 'kind': 'grasp', 'title_en': 'close on an object', 'title_zh': '合上夹爪', 'status': 'candidate',
                'records': 1, 'task_runs': 1, 'sections': {'how_executed': [item]}}
    assert cards.check(card('In these records the fingers were closed in several short moves.'), records) == []
    for text in MIXED[:3]:
        assert any('pending review - a length or position' in p for p in cards.check(card(text), records)), text


# ---- R05 ---------------------------------------------------------------------------------------------------------------------
SOURCE = Path(__file__).resolve().parents[3] / 'ora-runtime/robodojo-runtime/source/RoboDojo/env/reward_manager/reward_manager.py'


class _Parser:
    def __init__(self, n): self.values = {}; self.env = None
    def initialize(self, env): self.env = env
    def _check_env_success(self, i): return self.env.success[i]
    def __getattr__(self, name): return lambda args: self.values.get(name, 0.)


def _manager():
    """The original RewardManager class, taken out of its file (the file imports the simulator)."""
    if not SOURCE.is_file(): pytest.skip('original reward manager not on this machine')
    node = next(n for n in ast.parse(SOURCE.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'RewardManager')
    space = {'Any': typing.Any, 'List': typing.List, 'Tuple': typing.Tuple, 'Func_Parser': _Parser, 'safe_deepcopy_keep_callable': copy.deepcopy}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), 'exec'), space); return space['RewardManager']


def _evaluate(tmp_path, setup, ticks):
    import comparison_table as ct, scoring_explained as se
    from backend_isaac_scoring import OfflineEvaluation
    run = tmp_path/'formal-x'; (run/'public'/'history').mkdir(parents=True); (run/'ledger').mkdir()
    manager = _manager()(1); env = types.SimpleNamespace(reward_manager=manager, take_action_cnt=[0], step_lim=100, success=[True])
    manager.env = env; manager.func_parser.env = env
    session = types.SimpleNamespace(environment=env, config={'task': 't'}, official_terminal=None, original_native_step_limit=1, _fault=lambda c: None,
                                    _persist_receipt=lambda r, **kw: r, output_root=run)
    setup(manager); guard = OfflineEvaluation(session)
    for values in ticks: manager.func_parser.values = values; manager.step(); env.take_action_cnt[0] += 1
    evaluation = guard.finish()
    (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1})); (run/'trial-report.json').write_text('{}')
    # v0.4.46 (Codex review 2026-11-17, item 14): finish() has already written this file (through a temporary file and a
    # rename). Writing a shorter text over it in place left the old tail behind on the project's data mount (fuse2fs), and
    # four tests failed there only. The file is replaced the same way the harness writes it.
    target = run/'private-offline-evaluation.json'; temporary = target.with_name(target.name + '.test-tmp')
    temporary.write_text(json.dumps(evaluation)); os.replace(temporary, target)
    return evaluation, se.read(evaluation), ct.row(run)['original_scoring']


HOME = ('all_robot_back_to_origin', {})


def test_a_triggered_counter_short_of_its_number_is_not_reported_as_only_the_arms_missing(tmp_path):
    evaluation, parsed, table = _evaluate(tmp_path, lambda m: (m.check([HOME]), m.trigger_query([('when', {})], [('event', {})], 1)),
                                          [{'all_robot_back_to_origin': 0, 'when': 1, 'event': 0}])
    assert evaluation['original_reward'] == [0.0]
    written = evaluation['original_conditions_still_unmet']['explained']['triggered_counters']
    assert [(c['allowed'], c['counted'], c['mode']) for c in written] == [(1, 0, 'level')]
    assert parsed['counters_ok'] is False and table['counters_ok'] is False and table['only_arms_home_missing'] is False
    assert [(c['where'], c['part'], c['names']) for c in table['counters']] == [('triggered_counters', 'when', ['when']), ('triggered_counters', 'conditions', ['event'])]
    assert table['object_conditions_not_held'] == []          # a counter is not an object condition; it is listed apart


def test_a_triggered_counter_over_its_number_is_not_reported_as_only_the_arms_missing(tmp_path):
    evaluation, parsed, table = _evaluate(tmp_path, lambda m: (m.check([HOME]), m.trigger_query([('when', {})], [('event', {})], 0)),
                                          [{'all_robot_back_to_origin': 0, 'when': 1, 'event': 1}])
    assert evaluation['original_reward'] == [0.0] and parsed['counters_ok'] is False and table['only_arms_home_missing'] is False


def test_both_kinds_of_counter_at_their_number_leave_only_the_arms(tmp_path):
    evaluation, parsed, table = _evaluate(tmp_path, lambda m: (m.check([HOME]), m.query([('never', {})], 0), m.trigger_query([('when', {})], [('event', {})], 1)),
                                          [{'all_robot_back_to_origin': 0, 'when': 1, 'event': 1, 'never': 0}])
    assert evaluation['original_reward'] == [0.0] and parsed['counters_ok'] is True and table['only_arms_home_missing'] is True


def _old_file(**extra):
    home = {'condition': 'all_robot_back_to_origin {}', 'last_value': 0., 'last_tick_evaluated': 10}
    return {'original_reward': [0.], 'original_conditions_still_unmet': {'explained': {'sequential_groups': [{'conditions': [home]}], 'counters': []}}, **extra}


def test_a_file_from_before_v0443_says_not_known_unless_it_shows_there_is_no_triggered_counter():
    import scoring_explained as se
    parsed = se.read(_old_file())
    assert parsed['counters_ok'] is None and 'triggered_counters: not written' in parsed['counters_unknown_reason']
    assert se.read(_old_file(state_at_original_tick_limit={'triggered_counters_required_and_counted': []}))['counters_ok'] is True
    assert se.read(_old_file(state_at_original_tick_limit={'triggered_counters_required_and_counted': [[1, 0]]}))['counters_ok'] is None
    off = _old_file(); off['original_conditions_still_unmet']['explained']['counters'] = [{'conditions': [], 'allowed': 0, 'counted': 2}]
    assert se.read(off)['counters_ok'] is False                      # one counter known to be off its number is enough


def test_the_table_leaves_only_arms_home_missing_open_for_such_a_file(tmp_path):
    import comparison_table as ct
    run = tmp_path/'formal-y'; (run/'public'/'history').mkdir(parents=True); (run/'ledger').mkdir()
    (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1})); (run/'trial-report.json').write_text('{}')
    (run/'private-offline-evaluation.json').write_text(json.dumps(_old_file()))
    s = ct.row(run)['original_scoring']
    assert s['arms_home_not_held'] is True and s['object_conditions_not_held'] == [] and s['counters_ok'] is None and s['only_arms_home_missing'] is None

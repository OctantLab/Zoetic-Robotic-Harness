"""v0.4.44 (user decisions 2026-11-17).

1. The scene read tools are called scene_read and scene_read_all (scene_truth, scene_truth_todos until v0.4.43); what the
   model reads about them carries no "truth", "oracle" or "privileged"; readers of task runs take the old names too.
2. The host reads the original conditions a second time without all_robot_back_to_origin ("by the task sentence") and
   reports it beside the original result. Nothing of it is shown to the model.
"""
import json, sys
from pathlib import Path
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tools'))
from test_v0443 import _evaluate, HOME

OLD_WORDS = ('truth', 'oracle', 'privileged', 'ground')


def _definition(name, description, properties): return {'name': name, 'description': description, 'properties': properties}


def test_the_model_sees_the_new_names_and_no_old_wording():
    import truth_tools, formal_cli, prompt_mode
    read, = truth_tools.definitions(_definition); everything, = truth_tools.todos_definitions(_definition)
    assert (read['name'], everything['name'], truth_tools.TODOS_DIR) == ('scene_read', 'scene_read_all', 'scene_read_all')
    prompt_mode.configure({})
    texts = [json.dumps(read), json.dumps(everything), formal_cli.todos_note(), (HERE/'PRIVILEGED_MANUAL.txt').read_text()]
    for text in texts:
        for word in OLD_WORDS: assert word not in text.lower(), (word, text[:80])
    assert everything['description'].startswith('The complete simulator description of the scene. Everything scene_read returns, plus ')
    assert '/task/scene_read_all/' in everything['description'] and 'which contains the original success conditions' in everything['description']
    source = (HERE/'truth_tools.py').read_text()
    assert "'source': 'simulator direct read, complete'" in source and 'privileged simulator ground truth' not in source


def test_registry_and_readers_take_old_and_new_names(tmp_path):
    from tool_registry import GROUPS, REQUIRES
    import comparison_table as ct, experience_extract as ex, experience_records as er
    for new, old in (('scene_read', 'scene_truth'), ('scene_read_all', 'scene_truth_todos')):
        assert GROUPS[new] == GROUPS[old] and REQUIRES[new] == REQUIRES[old] == 'scene_truth'      # the backend capability keeps its name
        assert new in ex.DIRECT_READ_TOOLS and old in ex.DIRECT_READ_TOOLS
    run = tmp_path/'formal-x'; (run/'public'/'history').mkdir(parents=True); (run/'ledger').mkdir()
    (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1})); (run/'trial-report.json').write_text('{}')
    (run/'private-tool-calls.jsonl').write_text('\n'.join(json.dumps({'tool': t, 'status': 'ok'}) for t in ('scene_truth', 'scene_read', 'scene_read', 'observe')))
    assert ct.row(run)['tools']['scene_read'] == 3


# ---- the reading without the arms-home condition -----------------------------------------------------------------------------
def _names(conditions): return [str(c).split(' ')[0] for c in conditions]      # the manager writes env_idx into the arguments


def _first(evaluation): return evaluation['original_conditions_still_unmet']['explained']['sequential_groups'][0]['conditions']


def test_objects_done_and_arms_not_home_reads_done_beside_an_original_zero(tmp_path):
    evaluation, parsed, table = _evaluate(tmp_path, lambda m: m.check([('in_box', {}), HOME]), [{'in_box': 1, 'all_robot_back_to_origin': 0}] * 3)
    sentence = evaluation['task_sentence_readout']
    assert evaluation['original_reward'] == [0.0] and evaluation['original_final_task_condition'] is False       # the original result stands
    assert sentence['held'] is True and sentence['arms_home_was_among_the_remaining_conditions'] is True and sentence['conditions_not_held'] == []
    assert sentence['shown_to_the_model'] is False and sentence['left_out'] == 'all_robot_back_to_origin'
    assert [row['evaluations'] for row in _first(evaluation)] == [3, 3]         # the second reading did not go through the listener
    row = __import__('comparison_table').row(tmp_path/'formal-x')
    assert row['task_sentence']['held'] is True and row['task_sentence']['basis'].startswith('evaluated by the host')
    assert row['original_scoring']['reward'] == 0. and row['original_scoring']['only_arms_home_missing'] is True


def test_an_object_condition_not_held_reads_not_done(tmp_path):
    evaluation, _, _ = _evaluate(tmp_path, lambda m: m.check([('in_box', {}), ('settled', {}), HOME]), [{'in_box': 1, 'settled': 0, 'all_robot_back_to_origin': 1}])
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is False and _names(sentence['conditions_not_held']) == ['settled']


def test_everything_held_reads_done_in_both(tmp_path):
    evaluation, _, _ = _evaluate(tmp_path, lambda m: m.check([('in_box', {}), HOME]), [{'in_box': 1, 'all_robot_back_to_origin': 1}])
    assert evaluation['original_reward'] == [1.0] and evaluation['task_sentence_readout']['held'] is True
    assert evaluation['task_sentence_readout']['arms_home_was_among_the_remaining_conditions'] is False      # nothing was left to read


def test_a_counter_off_its_number_reads_not_done(tmp_path):
    evaluation, _, _ = _evaluate(tmp_path, lambda m: (m.check([('in_box', {}), HOME]), m.query([('lifted', {})], 0)),
                                 [{'in_box': 1, 'all_robot_back_to_origin': 0, 'lifted': 1}])
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is False and sentence['counters_at_their_number'] is False and sentence['conditions_not_held'] == []


def test_a_later_group_is_read_on_the_final_state_too(tmp_path):
    evaluation, _, _ = _evaluate(tmp_path, lambda m: (m.check([HOME]), m.check([('second', {})])), [{'all_robot_back_to_origin': 0, 'second': 0}])
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is False and _names(sentence['conditions_not_held']) == ['second'] and len(sentence['sequential_groups']) == 2


def test_what_cannot_be_decided_reads_not_known(tmp_path):
    evaluation, _, _ = _evaluate(tmp_path/'a', lambda m: (m.check([HOME]), m.trigger_check([('when', {})], [('then', {})])),
                                 [{'all_robot_back_to_origin': 0, 'when': 0, 'then': 0}])
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is None and 'triggered group' in sentence['not_known_because'][0] and _names(sentence['triggered_groups_not_evaluated'][0]['then']) == ['then']
    evaluation, _, _ = _evaluate(tmp_path/'b', lambda m: m.check([[('in_box', {}), HOME]]), [{'in_box': 0, 'all_robot_back_to_origin': 0}])
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is not True and any('either-or' in why for why in sentence['not_known_because'])


def test_an_older_file_is_derived_and_says_so(tmp_path):
    import comparison_table as ct
    def row(name, explained, reward=0.):
        run = tmp_path/name/'formal-x'; (run/'public'/'history').mkdir(parents=True); (run/'ledger').mkdir()
        (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1})); (run/'trial-report.json').write_text('{}')
        (run/'private-offline-evaluation.json').write_text(json.dumps({'original_reward': [reward], 'original_conditions_still_unmet': {'explained': explained}}))
        return ct.row(run)['task_sentence']
    home = {'condition': 'all_robot_back_to_origin {}', 'last_value': 0., 'last_tick_evaluated': 9}
    done = {'condition': 'in_box {}', 'last_value': 1., 'last_tick_evaluated': 9}; open_ = {'condition': 'in_box {}', 'last_value': 0., 'last_tick_evaluated': 9}
    both = {'counters': [], 'triggered_counters': []}
    assert row('a', {'sequential_groups': [{'conditions': [done, home]}], **both})['held'] is True
    assert row('b', {'sequential_groups': [{'conditions': [open_, home]}], **both}) == {
        'held': False, 'basis': 'derived from the last result of each original condition (file written before v0.4.44)', 'conditions_not_held': ['in_box'], 'not_known_because': []}
    assert row('c', {'sequential_groups': [{'conditions': [done, home]}], 'counters': []})['held'] is None        # triggered counters not written: not known
    never = {'condition': 'in_box {}', 'evaluations': 0}
    assert row('e', {'sequential_groups': [{'conditions': [home, never]}], **both})['held'] is None                 # the manager stopped at arms-home: the object condition was never read
    assert row('d', {}, reward=1.)['held'] is True and 'not known' in ct.markdown([ct.row(tmp_path/'c'/'formal-x')])

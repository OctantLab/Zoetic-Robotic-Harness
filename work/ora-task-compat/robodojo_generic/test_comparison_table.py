"""comparison_table.py: arms-home is kept apart from the object conditions; self-check words are counted (v0.4.34)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import comparison_table as ct


def _run(tmp_path, conditions, reward):
    run = tmp_path/'formal-x'; (run/'public'/'history').mkdir(parents=True); (run/'ledger').mkdir()
    (run/'config.json').write_text(json.dumps({'task': 't', 'layout_id': 1, 'depth_camera': False, 'model_backends': 'disabled'}))
    (run/'trial-report.json').write_text(json.dumps({'termination': 'policy_declaration', 'model_calls': 2, 'elapsed_model_s': 10.}))
    (run/'private-offline-evaluation.json').write_text(json.dumps({'original_reward': [reward], 'original_conditions_still_unmet': {'explained': {
        'sequential_groups': [{'conditions': [{'condition': f'{name} {{}}', 'last_value': value} for name, value in conditions]}],
        'counters': [], 'triggered_counters': []}}}))       # both kinds of counter written, none registered (as a host from v0.4.43 writes it)
    (run/'ledger'/'index.json').write_text(json.dumps({'totals': {'requests': 3, 'tokens': {'input_tokens': 2000000}}}))
    (run/'private-tool-calls.jsonl').write_text('\n'.join(json.dumps({'tool': t, 'status': 'ok'}) for t in ('observe', 'scene_truth', 'mark_point')))
    for i, text in enumerate(('none', 'partly: moved, not at the target')):
        (run/'public'/'history'/f'round-{i:04d}.json').write_text(json.dumps({'round': i, 'report': {'previous_step_check': text}}))
    return run


def test_arms_home_is_listed_apart(tmp_path):
    r = ct.row(_run(tmp_path, [('is_A_in_B', 1.), ('all_robot_back_to_origin', 0.)], 0.))
    s = r['original_scoring']
    assert r['group'] == 'sensors only, depth off' and s['only_arms_home_missing'] and s['object_conditions_not_held'] == [] and s['reward'] == 0.
    assert r['tools']['depth_tools'] == 1 and r['tools']['scene_read'] == 1 and r['self_check_first_word'] == {'none': 1, 'partly': 1}
    assert r['spatial_measure'] is None and 'yes' in ct.markdown([r])


def test_object_condition_not_held(tmp_path):
    s = ct.row(_run(tmp_path, [('is_A_in_B', 0.), ('all_robot_back_to_origin', None)], 0.))['original_scoring']
    assert s['object_conditions_not_held'] == ['is_A_in_B'] and not s['only_arms_home_missing']


def test_either_or_condition_is_read(tmp_path):
    run = _run(tmp_path, [('is_A_on_B', 1.)], 0.); path = run/'private-offline-evaluation.json'; data = json.loads(path.read_text())
    data['original_conditions_still_unmet']['explained']['sequential_groups'][0]['conditions'] += [
        {'any_of': [{'condition': 'in_circle {}', 'last_value': 0.}, {'condition': 'in_box {}', 'last_value': 0.}]},
        {'condition': 'all_robot_back_to_origin {}', 'last_value': None}]
    path.write_text(json.dumps(data)); s = ct.row(run)['original_scoring']
    assert s['object_conditions_not_held'] == ['in_circle or in_box'] and not s['only_arms_home_missing']
    assert s['never_evaluated'] == ['all_robot_back_to_origin']


def test_evaluation_seed_directory_is_kept_apart(tmp_path):
    # v0.4.5x: --eval-seed selects Eval_Layout/.../<seed>/; layout 10 of seed 0 and of seed 1 are different scenes.
    run = _run(tmp_path, [('is_A_in_B', 1.)], 1.); config = json.loads((run/'config.json').read_text())
    (run/'config.json').write_text(json.dumps(dict(config, eval_seed=1)))
    r = ct.row(run)
    assert r['eval_seed'] == 1 and 'eval seed 1' in ct.markdown([r])
    old = ct.row(_run(tmp_path/'old', [('is_A_in_B', 1.)], 1.))
    assert old['eval_seed'] == 0 and 'eval seed' not in ct.markdown([old])

"""Host-side table of finished task runs for a comparison batch (v0.4.34).

One row per task run: which switches it ran with, what the original scoring says (with "arms back at the origin"
kept apart from the conditions about the objects), how much it cost (rounds, requests, tokens, control ticks, model
seconds), which tools were called how often, what the model wrote about its own previous step, and the summary of
spatial_measure.py. HOST ONLY: it reads private-offline-evaluation.json and private-tool-calls.jsonl; the output is
never mounted for a model and is not read by the experience tools.

Usage: comparison_table.py <run> [<run> ...] --out DIR      # writes DIR/comparison-table.json and .md
"""
import argparse
import collections
import json
import os
from pathlib import Path

import spatial_measure

SCHEMA = 'comparison-table.v1'
HOME = 'all_robot_back_to_origin'
DEPTH_TOOLS = ('mark_point', 'geometry_query', 'align_plan')
SELF_CHECK = ('met', 'partly', 'not_met', 'none')


def _json(path, default=None):
    try: return json.loads(Path(path).read_text())
    except (OSError, ValueError): return default


def group(config):
    """Plain name of the information a run gave its model, from the switches in config.json."""
    models = config.get('model_backends') not in (None, 'disabled')
    if config.get('depth_camera') is False: return 'depth off'
    if config.get('scene_truth_todos'): return 'full information'
    if config.get('privileged_scene_info'): return 'coordinates open + SAM3/Contact-GraspNet' if models else 'coordinates open'
    return 'sensors only + SAM3/Contact-GraspNet' if models else 'sensors only, no perception models'


def conditions(evaluation):
    """Conditions of the original scoring that were still listed at the end: (name, held on its last evaluation)."""
    explained = (evaluation.get('original_conditions_still_unmet') or {}).get('explained') or {}
    out = []

    def name(c): return str(c.get('condition', '')).split(' ')[0]
    for key in ('sequential_groups', 'triggered', 'at_the_end'):
        for item in explained.get(key) or []:
            for c in item.get('conditions') or []:
                members = c.get('any_of') or [c]      # an either-or entry holds when any of its members holds
                values = [m.get('last_value') for m in members]; known = [v for v in values if v is not None]
                firsts = [m.get('first_tick_positive') for m in members if m.get('first_tick_positive') is not None]
                out.append({'condition': ' or '.join(name(m) for m in members), 'where': key,
                            'held_at_last_evaluation': None if not known else any(v > 0 for v in known),
                            'evaluated': bool(known), 'first_tick_positive': min(firsts) if firsts else None})
    return out


def self_checks(run):
    """What the model wrote in previous_step_check, by its first word (the field is free text after that word)."""
    counts = collections.Counter(); rounds = 0
    for path in sorted((Path(run)/'public'/'history').glob('round-*.json')):
        report = (_json(path, {}) or {}).get('report') or {}; rounds += 1
        text = str(report.get('previous_step_check') or '').strip().lower()
        if not text: counts['missing'] += 1; continue
        word = text.replace(':', ' ').replace(',', ' ').split()[0]
        counts[word if word in SELF_CHECK else 'other'] += 1
    return rounds, dict(counts)


def tool_calls(run):
    names = collections.Counter(); status = collections.Counter(); path = Path(run)/'private-tool-calls.jsonl'
    if not path.is_file(): return None, None
    for line in path.read_text().splitlines():
        if not line.strip(): continue
        try: row = json.loads(line)
        except ValueError: continue
        names[str(row.get('tool') or row.get('name'))] += 1; status[str(row.get('status'))] += 1
    return dict(names), dict(status)


def row(run):
    run = Path(run); config = _json(run/'config.json', {}); report = _json(run/'trial-report.json', {})
    evaluation = _json(run/'private-offline-evaluation.json', {}); ledger = (_json(run/'ledger'/'index.json', {}) or {}).get('totals') or {}
    listed = conditions(evaluation); unmet = [c['condition'] for c in listed if c['held_at_last_evaluation'] is not True]
    never = [c['condition'] for c in listed if not c['evaluated']]
    names, status = tool_calls(run); rounds, checks = self_checks(run)
    measure = spatial_measure.measure(run)['summary'] if (run/'private-physics.jsonl.gz').is_file() else None
    reward = evaluation.get('original_reward'); reward = reward[0] if isinstance(reward, list) and reward else reward
    tokens = ledger.get('tokens') or {}
    return {'task': config.get('task'), 'layout_id': config.get('layout_id'), 'run': run.name, 'group': group(config),
            'harness_release': config.get('harness_release') or report.get('harness_release'), 'finished': bool(report),
            'switches': {'depth_camera': config.get('depth_camera', True), 'privileged_scene_info': bool(config.get('privileged_scene_info')),
                         'model_backends': config.get('model_backends'), 'single_run_memory_hindsight': bool(config.get('single_run_memory_hindsight'))},
            'original_scoring': {'reward': reward, 'final_task_condition': evaluation.get('original_final_task_condition'),
                                 'conditions_listed_at_end': listed, 'not_held': unmet, 'never_evaluated': never,
                                 'object_conditions_not_held': [c for c in unmet if c != HOME],
                                 'only_arms_home_missing': bool(unmet) and all(c == HOME for c in unmet),
                                 'first_tick_all_met': evaluation.get('first_tick_all_condition_groups_met'),
                                 'original_tick_limit': evaluation.get('original_tick_limit'), 'applied_tick_limit': evaluation.get('applied_tick_limit'),
                                 'met_within_original_tick_limit': evaluation.get('met_within_original_tick_limit'),
                                 'control_ticks_used': evaluation.get('private_steps_at_end')},
            'cost': {'termination': report.get('termination'), 'rounds': rounds, 'model_calls': report.get('model_calls'),
                     'requests': ledger.get('requests'), 'commands': ledger.get('commands'), 'input_tokens': tokens.get('input_tokens'),
                     'cached_input_tokens': tokens.get('cached_input_tokens'), 'output_tokens': tokens.get('output_tokens'),
                     'model_seconds': report.get('elapsed_model_s'), 'wall_seconds': report.get('elapsed_wall_s')},
            'tools': {'calls': names, 'status': status, 'depth_tools': None if names is None else sum(names.get(n, 0) for n in DEPTH_TOOLS),
                      'scene_truth': None if names is None else names.get('scene_truth', 0)},
            'self_check_first_word': checks, 'spatial_measure': measure}


def _n(value, digits=0):
    if value is None: return '-'
    if isinstance(value, bool): return 'yes' if value else 'no'
    if isinstance(value, float): return f'{value:.{digits}f}'
    return str(value)


def markdown(rows):
    head = ['task', 'layout', 'group', 'run', 'object conditions not held', 'arms home missing', 'original reward', 'within original limit',
            'ticks used / original limit', 'rounds', 'requests', 'input tokens (M)', 'model s', 'depth tools', 'scene_truth',
            'closes', 'closes with a lift', 'first close: horizontal mm', 'self check']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|'*len(head)]
    for r in sorted(rows, key=lambda r: (str(r['task']), r['group'], r['run'])):
        s, c, t, m = r['original_scoring'], r['cost'], r['tools'], r['spatial_measure'] or {}
        first = m.get('closing_horizontal_m_first')
        cells = [r['task'], r['layout_id'], r['group'], r['run'], ', '.join(s['object_conditions_not_held']) or 'none',
                 _n(HOME in s['not_held']), _n(s['reward'], 1), _n(s['met_within_original_tick_limit']),
                 f"{_n(s['control_ticks_used'])} / {_n(s['original_tick_limit'])}", c['rounds'], _n(c['requests']),
                 _n(None if c['input_tokens'] is None else c['input_tokens']/1e6, 2), _n(c['model_seconds']), _n(t['depth_tools']), _n(t['scene_truth']),
                 _n(m.get('closes')), _n(m.get('closes_after_which_an_object_rose')), _n(None if first is None else first*1000., 1),
                 ' '.join(f'{k}:{v}' for k, v in sorted(r['self_check_first_word'].items())) or '-']
        lines.append('| ' + ' | '.join(str(x) for x in cells) + ' |')
    return '\n'.join(lines) + '\n'


def write(runs, out):
    rows = [row(run) for run in runs]; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    data = {'schema': SCHEMA, 'host_only': True, 'rows': rows,
            'reading_notes': ['"arms home missing" is the original condition all_robot_back_to_origin; it is listed apart from the conditions about the objects',
                              'a run in which every condition held has no condition listed at the end',
                              'self check counts the first word the model wrote in previous_step_check; it is the model\'s own statement, not a measurement']}
    for name, text in (('comparison-table.json', json.dumps(data, indent=1, ensure_ascii=False)), ('comparison-table.md', markdown(rows))):
        target = out/name; temporary = target.with_name(name + '.tmp'); temporary.write_text(text); os.replace(temporary, target)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0]); parser.add_argument('runs', nargs='+'); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv); data = write(args.runs, args.out); print(markdown(data['rows']))


if __name__ == '__main__':
    main()

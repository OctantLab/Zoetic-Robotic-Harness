"""Host-side table of finished task runs for a comparison batch (v0.4.34).

One row per task run: which switches it ran with, what the original scoring says (with "arms back at the origin"
kept apart from the conditions about the objects), how much it cost (rounds, requests, tokens, control ticks, model
seconds), which tools were called how often, what the model wrote about its own previous step, and the summary of
spatial_measure.py. HOST ONLY: it reads private-offline-evaluation.json and private-tool-calls.jsonl (or, for runs
before that file existed, private-tool-timing.jsonl), request.json for the policy model; the output is never mounted for
a model and is not read by the experience tools.

Spatial reads (v0.4.50, Codex review of v0.4.49): a call counts as a read only when it returned successfully (status
"ok" in the host's tool record and no success=false / refused / skipped in its result); scene_read (scene_truth before
v0.4.44) and scene_read_all (scene_truth_todos before) are two numbers; refused or failed attempts are a third.
The host's tool record holds every call through the tool entry, the calls a run_program program made included.

Usage: comparison_table.py <run> [<run> ...] --out DIR      # writes DIR/comparison-table.json and .md
"""
import argparse
import collections
import json
import os
from pathlib import Path

import scoring_explained
import spatial_measure

SCHEMA = 'comparison-table.v1'
HOME = 'all_robot_back_to_origin'
DEPTH_TOOLS = ('mark_point', 'geometry_query', 'align_plan')
SCENE_READ = ('scene_read', 'scene_truth')                 # the name until v0.4.43 is the second
SCENE_READ_ALL = ('scene_read_all', 'scene_truth_todos')
DEFAULT_MODEL = 'gpt-6-astra'                              # the policy model of runs whose request.json names none
SELF_CHECK = ('met', 'partly', 'not_met', 'none')


def _json(path, default=None):
    try: return json.loads(Path(path).read_text())
    except (OSError, ValueError): return default


def information(config):
    """The independent settings that decide what a run gave its model (v0.4.46); group() derives its name from them.

    Codex review 2026-11-17, item 12: depth off can be combined with each of the three information modes. The name was
    decided by depth first, so all three were called "depth off", and the exported switches left out the full-information
    switch, which made a coordinates-open row and a full-information row identical."""
    mode = 'full_information' if config.get('scene_truth_todos') else ('coordinates_open' if config.get('privileged_scene_info') else 'sensors_only')
    return {'mode': mode, 'skill_mode': config.get('skill_mode', 'legacy_composite'),
            'depth': config.get('depth_camera') is not False,
            'sam3_and_contact_graspnet': config.get('model_backends') not in (None, 'disabled'),
            'spatial_guidance': config.get('spatial_guidance'), 'require_read': config.get('require_read'),
            'no_task_hints': bool(config.get('clean_prompts')), 'single_run_memory': bool(config.get('single_run_memory_hindsight'))}


def group(config, model=None):
    """Plain name of the information a run gave its model, from the switches in config.json.

    v0.4.50: with ``model`` other than the default policy model (gpt-6-astra) the name ends in ", model <name>", so two
    runs of the same task, layout and switches with different models are not one group; the names of default-model runs
    are as before. v0.6.0: when ``skill_mode`` is set in config, ``, skill <mode>`` keeps atomic and legacy_composite separate."""
    suffix = f', model {model}' if model and model != DEFAULT_MODEL else ''
    if config.get('skill_mode'):
        suffix += f", skill {config['skill_mode']}"
    return _group(config) + suffix


def _group(config):
    models = config.get('model_backends') not in (None, 'disabled')
    # --require-read existed in v0.4.36-v0.4.39 only (removed in v0.4.40); runs of those versions keep it in their group name
    forced = {'depth': ', depth reading required', 'scene': ', scene reading required'}.get(config.get('require_read'), '')
    # v0.4.40: --spatial-guidance is part of the group name too
    forced += {'first': ', spatial guidance: first', 'pointer': ', spatial guidance: pointer'}.get(config.get('spatial_guidance'), '')
    # v0.4.46: the information mode comes first, depth off is added to it. A sensors-only run with depth off was called
    # "depth off" until v0.4.45 and is "sensors only, depth off" now.
    if config.get('depth_camera') is False:
        return {'full_information': 'full information', 'coordinates_open': 'coordinates open', 'sensors_only': 'sensors only'}[information(config)['mode']] + ', depth off' + forced
    if config.get('scene_truth_todos'): return 'full information' + forced
    if config.get('privileged_scene_info'): return ('coordinates open + SAM3/Contact-GraspNet' if models else 'coordinates open') + forced
    return ('sensors only + SAM3/Contact-GraspNet' if models else 'sensors only, no perception models') + forced


def conditions(evaluation):
    """(conditions of the original scoring still listed at the end, why they are not known, parts that could not be read).

    Read through scoring_explained (v0.4.35): triggered groups (when/then), end-only groups (a list of lists) and nested
    either-or / all-of entries each have their own shape. held_at_last_evaluation is True, False or None (not known)."""
    parsed = scoring_explained.read(evaluation)
    out = [{'condition': e['condition'], 'where': e['where'], 'part': e['part'], 'group': e['group'], 'names': e['names'],
            'held_at_last_evaluation': e['held'], 'evaluated': e['evaluated'], 'first_tick_positive': e['first_tick_positive'],
            'last_tick_evaluated': e['last_tick_evaluated'], 'stale': e['stale'],
            **({'allowed': e['allowed'], 'counted': e['counted']} if 'allowed' in e else {})} for e in parsed['entries']]
    return out, (None if parsed['available'] else parsed['reason']), parsed['errors'], parsed['counters_ok'], parsed.get('counters_unknown_reason')


def task_sentence(evaluation, known, objects_not_held, objects_seen_not_held, home_not_held, counters_ok):
    """The task without the arms-home condition: {'held': True / False / None, 'basis', 'conditions_not_held'}.

    From v0.4.44 the host evaluates it on the final state (task_sentence_readout). For an older file it is derived from
    the manager's last result of each condition: held when the original reward is 1 or only the arms-home condition is
    missing; not held when the manager's newest result of a condition about the objects is "not held" (a condition it
    never reached, or an older result, does not decide it); otherwise not known."""
    readout = evaluation.get('task_sentence_readout')
    if isinstance(readout, dict) and 'held' in readout:
        return {'held': readout.get('held'), 'basis': 'evaluated by the host on the final state, all_robot_back_to_origin left out',
                'conditions_not_held': readout.get('conditions_not_held'), 'not_known_because': readout.get('not_known_because') or []}
    basis = 'derived from the last result of each original condition (file written before v0.4.44)'
    reward = evaluation.get('original_reward'); reward = reward[0] if isinstance(reward, list) and reward else reward
    if isinstance(reward, (int, float)) and reward >= 1: return {'held': True, 'basis': basis, 'conditions_not_held': [], 'not_known_because': []}
    if not known: return {'held': None, 'basis': basis, 'conditions_not_held': None, 'not_known_because': ['the conditions left at the end are not known']}
    if objects_seen_not_held or counters_ok is False: return {'held': False, 'basis': basis, 'conditions_not_held': objects_not_held, 'not_known_because': []}
    if objects_not_held: return {'held': None, 'basis': basis, 'conditions_not_held': objects_not_held,
                                 'not_known_because': ['the conditions about the objects were not reached by the manager on its last tick, or their result is older']}
    if home_not_held and counters_ok is True: return {'held': True, 'basis': basis, 'conditions_not_held': [], 'not_known_because': []}
    return {'held': None, 'basis': basis, 'conditions_not_held': objects_not_held,
            'not_known_because': ['the file does not say whether every counter stood at its number' if counters_ok is None else 'reward 0 with no condition listed as not held']}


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


def succeeded(row):
    """A tool call that returned successfully: status ok and a result that is not a refusal (v0.4.50). A tool that
    raised has the exception name as its status; scene_read refuses unknown labels with success=false."""
    if row.get('status') != 'ok': return False
    result = row.get('result')
    if 'result' not in row: return True                  # private-tool-timing.jsonl: the status is all there is
    if not isinstance(result, dict): return result is not None
    return not (result.get('success') is False or result.get('refused') or result.get('skipped') is True or 'raised' in result)


def _rows(run):
    """(rows, file used): the host's complete tool record, or the timing log of runs before it existed."""
    for name in ('private-tool-calls.jsonl', 'private-tool-timing.jsonl'):
        path = Path(run)/name
        if not path.is_file(): continue
        rows = []
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            try: row = json.loads(line)
            except ValueError: continue
            if isinstance(row, dict): rows.append(row)
        return rows, name
    return None, None


def tool_calls(run):
    names, status, _ = tool_record(run)
    return names, status


def tool_record(run):
    """(calls by name, calls by status, spatial reads) from the host's tool record (v0.4.50 adds the third)."""
    rows, source = _rows(run)
    if rows is None: return None, None, None
    names = collections.Counter(); status = collections.Counter(); good = collections.Counter(); bad = collections.Counter()
    for row in rows:
        name = str(row.get('tool') or row.get('name')); names[name] += 1; status[str(row.get('status'))] += 1
        (good if succeeded(row) else bad)[name] += 1
    count = lambda c, tools: sum(c.get(n, 0) for n in tools)
    reads = {'scene_read': count(good, SCENE_READ), 'scene_read_all': count(good, SCENE_READ_ALL), 'depth_tools': count(good, DEPTH_TOOLS),
             'refused_or_failed': {'scene_read': count(bad, SCENE_READ), 'scene_read_all': count(bad, SCENE_READ_ALL), 'depth_tools': count(bad, DEPTH_TOOLS)},
             'source': source + ('' if source == 'private-tool-calls.jsonl' else
                                 ' (status only: a refusal the tool returned as a result, not raised, cannot be told apart and counts as a read)'),
             'includes_calls_inside_programs': True}
    return dict(names), dict(status), reads


def row(run):
    run = Path(run); config = _json(run/'config.json', {}); report = _json(run/'trial-report.json', {})
    evaluation = _json(run/'private-offline-evaluation.json', {}); ledger = (_json(run/'ledger'/'index.json', {}) or {}).get('totals') or {}
    evaluation = evaluation if isinstance(evaluation, dict) else {}
    listed, unknown, unreadable, counters_ok, counters_why = conditions(evaluation if (run/'private-offline-evaluation.json').is_file() else None)
    deciding = [c for c in listed if c['where'] not in scoring_explained.COUNTER_PARTS]       # counters limit how often something may happen; they are listed apart
    unmet = [c['condition'] for c in deciding if c['held_at_last_evaluation'] is not True]
    never = [c['condition'] for c in deciding if not c['evaluated']]
    home = [c for c in deciding if c['names'] and all(n == HOME for n in c['names'])]
    home_not_held = [c['condition'] for c in home if c['held_at_last_evaluation'] is not True]
    objects_not_held = [c['condition'] for c in deciding if c not in home and c['held_at_last_evaluation'] is not True]
    known = unknown is None and not unreadable
    names, status, reads = tool_record(run); rounds, checks = self_checks(run)
    request = _json(run/'request.json', {}) or {}
    model = request.get('model') or config.get('policy_model') or DEFAULT_MODEL
    model_source = 'request.json' if request.get('model') else ('config.json policy_model' if config.get('policy_model') else f'default ({DEFAULT_MODEL}): request.json names no model')
    objects_seen_not_held = [c['condition'] for c in deciding if c not in home and c['held_at_last_evaluation'] is False and not c['stale']]
    sentence = task_sentence(evaluation, known, objects_not_held, objects_seen_not_held, home_not_held, counters_ok)
    measure = spatial_measure.measure(run)['summary'] if (run/'private-physics.jsonl.gz').is_file() else None
    reward = evaluation.get('original_reward'); reward = reward[0] if isinstance(reward, list) and reward else reward
    # v0.4.46 (Codex review 2026-11-17, item 03): the cost of a task run includes model calls that never became a round.
    # A ledger written from v0.4.46 carries that as whole_task_run; for an older ledger the numbers of the returned
    # rounds are used and the row says so (cost.scope).
    whole = ledger.get('whole_task_run') if isinstance(ledger.get('whole_task_run'), dict) else None
    apart = ledger.get('tokens_of_calls_without_a_round')
    scope = 'whole task run' if whole else ('rounds that returned only: this ledger was written before v0.4.46 and lists model calls without a round apart' if apart else 'whole task run (no model call without a round)')
    returned_only = {'requests': ledger.get('requests'), 'input_tokens': (ledger.get('tokens') or {}).get('input_tokens'), 'output_tokens': (ledger.get('tokens') or {}).get('output_tokens')}
    tokens = (whole or ledger).get('tokens') or {}
    # v0.4.41: a run with a request whose usage never came back has 'unknown' totals in the ledger and the sum of the
    # known requests beside it; the table then carries that sum as a lower bound (it raised on such runs before).
    lower = tokens.get('known_sum') if isinstance(tokens.get('known_sum'), dict) else None
    count = lambda key: tokens.get(key) if isinstance(tokens.get(key), (int, float)) else (lower or {}).get(key)
    # --eval-seed picks the evaluation layout directory; runs written before it existed used directory 0.
    return {'task': config.get('task'), 'layout_id': config.get('layout_id'), 'eval_seed': config.get('eval_seed', 0), 'run': run.name, 'group': group(config, model),
            'model': model, 'model_source': model_source, 'skill_mode': config.get('skill_mode', 'legacy_composite'),
            'harness_release': config.get('harness_release') or report.get('harness_release'), 'finished': bool(report),
            'information': information(config),
            'switches': {'skill_mode': config.get('skill_mode', 'legacy_composite'), 'depth_camera': config.get('depth_camera', True), 'privileged_scene_info': bool(config.get('privileged_scene_info')),
                         'scene_truth_todos': bool(config.get('scene_truth_todos')), 'clean_prompts': bool(config.get('clean_prompts')),
                         'model_backends': config.get('model_backends'), 'require_read': config.get('require_read'), 'spatial_guidance': config.get('spatial_guidance'), 'single_run_memory_hindsight': bool(config.get('single_run_memory_hindsight'))},
            'original_scoring': {'reward': reward, 'final_task_condition': evaluation.get('original_final_task_condition'),
                                 # v0.4.35: None (not known) when the evaluation is missing or a part of it could not be read;
                                 # an empty list then would have read as "nothing left".
                                 'conditions_known': known, 'conditions_unknown_reason': unknown, 'conditions_unreadable_parts': unreadable,
                                 'conditions_listed_at_end': listed if known else None, 'not_held': unmet if known else None,
                                 'never_evaluated': never if known else None,
                                 'object_conditions_not_held': objects_not_held if known else None,
                                 'arms_home_not_held': bool(home_not_held) if known else None,
                                 # a counter off its allowed number makes the original reward 0 whatever the conditions say
                                 # v0.4.43: None (not known) when a kind of counter is not written in the file; triggered counters are read too
                                 'counters_ok': counters_ok if known else None, 'counters_unknown_reason': counters_why if known else None,
                                 'only_arms_home_missing': (False if (objects_not_held or not home_not_held or counters_ok is False) else (True if counters_ok is True else None)) if known else None,
                                 'counters': [c for c in listed if c['where'] in scoring_explained.COUNTER_PARTS] if known else None,
                                 'first_tick_all_met': evaluation.get('first_tick_all_condition_groups_met'),
                                 'original_tick_limit': evaluation.get('original_tick_limit'), 'applied_tick_limit': evaluation.get('applied_tick_limit'),
                                 'met_within_original_tick_limit': evaluation.get('met_within_original_tick_limit'),
                                 'control_ticks_used': evaluation.get('private_steps_at_end')},
            # v0.4.44 (user 2026-11-17): the host's second reading, beside the original scoring and never instead of it
            'task_sentence': sentence,
            'physical_evaluation': physical_summary(config.get('task'), evaluation.get('physical_task_readout')),
            'cost': {'termination': report.get('termination'), 'rounds': rounds, 'model_calls': report.get('model_calls'),
                     'requests': (whole.get('requests') if isinstance(whole.get('requests'), int) else whole.get('requests_known_sum')) if whole else ledger.get('requests'),
                     'scope': scope, 'returned_rounds_only': returned_only, 'model_calls_without_a_round': (whole or {}).get('model_calls_without_a_round', None if not apart else 'listed apart in the ledger'),
                     'commands': ledger.get('commands'), 'input_tokens': count('input_tokens'),
                     'cached_input_tokens': count('cached_input_tokens'), 'output_tokens': count('output_tokens'),
                     'tokens_are_lower_bound': bool(lower) and not isinstance(tokens.get('input_tokens'), (int, float)), 'requests_without_usage': tokens.get('rows_without_numbers') if lower else 0,
                     'model_seconds': report.get('elapsed_model_s'), 'wall_seconds': report.get('elapsed_wall_s')},
            # v0.4.50: reads that returned successfully only; scene_read and scene_read_all apart (each with its name before
            # v0.4.44); refused or failed attempts in spatial_refused_or_failed. Calls made inside programs are included.
            'tools': {'calls': names, 'status': status, 'depth_tools': None if reads is None else reads['depth_tools'],
                      'scene_read': None if reads is None else reads['scene_read'], 'scene_read_all': None if reads is None else reads['scene_read_all'],
                      'spatial_refused_or_failed': None if reads is None else reads['refused_or_failed'],
                      'read_counts_source': None if reads is None else reads['source']},
            'self_check_first_word': checks, 'spatial_measure': measure}


def physical_summary(task, readout):
    """Normalized summary of the 7 M11 physical evaluation modules (covering 9 task names)."""
    if not isinstance(readout, dict) or not readout:
        return None
    if readout.get('available') is False or readout.get('error'):
        return {'available': False, 'error': readout.get('error', 'unavailable'), 'summary': f"error: {readout.get('error', 'unavailable')}"}
    if task == 'insert_tubes':
        tubes = readout.get('tubes') or {}
        ok = sum(1 for r in tubes.values() if r.get('passed') is True)
        return {'available': True, 'passed': readout.get('passed'), 'tubes_passed': ok, 'tubes_total': len(tubes),
                'summary': f"pass={_n(readout.get('passed'))} ({ok}/{len(tubes)})"}
    if task in ('hang_mugs', 'hang_mugs_random'):
        cnt = readout.get('geometry_count')
        return {'available': True, 'geometry_count': cnt, 'arms_home': readout.get('arms_home'),
                'summary': f"mugs={_n(cnt)}/3"}
    if task == 'pour_liquid_into_cup':
        cup = readout.get('cup'); total = readout.get('total'); frac = readout.get('cup_fraction_all')
        return {'available': True, 'cup': cup, 'total': total, 'cup_fraction_all': frac,
                'summary': f"cup={_n(cup)}/{_n(total)} ({_n(frac, 3)})"}
    if task == 'play_stacking_toy':
        cnt = readout.get('geometry_threaded_count'); total = len(readout.get('pieces') or {}) or 10
        return {'available': True, 'passed': readout.get('passed'), 'status': readout.get('status'),
                'geometry_threaded_count': cnt,
                'summary': f"pass={_n(readout.get('passed'))} ({_n(cnt)}/{total})"}
    if task == 'classify_objects':
        cls = readout.get('classification')
        return {'available': True, 'classification': cls, 'assignment': readout.get('category_basket_assignment'),
                'summary': f"class={_n(cls)}"}
    if task in ('stack_blocks', 'stack_bowls'):
        geom = readout.get('geometry_compatible')
        sup = (readout.get('support') or {}).get('supported_each_step_with_open_grippers')
        return {'available': True, 'geometry_compatible': geom, 'upright_condition': readout.get('upright_condition'),
                'supported_each_step_with_open_grippers': sup,
                'summary': f"geom={_n(geom)} support={_n(sup)}"}
    if task == 'fill_pen_holder':
        cnt = readout.get('inside_mouth_count'); total = len(readout.get('pens') or {}) or 4
        return {'available': True, 'passed': readout.get('passed'), 'status': readout.get('status'),
                'inside_mouth_count': cnt,
                'summary': f"pass={_n(readout.get('passed'))} ({_n(cnt)}/{total})"}
    return {'available': True, 'raw': readout, 'summary': 'present'}


def _n(value, digits=0):
    if value is None: return '-'
    if isinstance(value, bool): return 'yes' if value else 'no'
    if isinstance(value, float): return f'{value:.{digits}f}'
    return str(value)


def markdown(rows):
    head = ['task', 'layout', 'group', 'model', 'skill mode', 'run', 'object conditions not held', 'arms home missing', 'original reward', 'done without arms home', 'within original limit',
            'physical evaluation', 'ticks used / original limit', 'rounds', 'requests', 'input tokens (M)', 'cost scope', 'model s', 'depth tools', 'scene_read', 'scene_read_all', 'spatial refused/failed',
            'closes', 'closes with a lift', 'first close: horizontal mm', 'self check']
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '---|'*len(head)]
    for r in sorted(rows, key=lambda r: (str(r['task']), r['group'], r['run'])):
        s, c, t, m = r['original_scoring'], r['cost'], r['tools'], r['spatial_measure'] or {}
        p = r.get('physical_evaluation') or {}
        first = m.get('closing_horizontal_m_first')
        failed = t.get('spatial_refused_or_failed')
        layout = r['layout_id'] if not r.get('eval_seed') else f"{r['layout_id']} (eval seed {r['eval_seed']})"
        cells = [r['task'], layout, r['group'], r.get('model', DEFAULT_MODEL), r.get('skill_mode', 'legacy_composite'), r['run'],
                 'not known' if s['object_conditions_not_held'] is None else (', '.join(s['object_conditions_not_held']) or 'none'),
                 _n(s['arms_home_not_held']), _n(s['reward'], 1), 'not known' if r['task_sentence']['held'] is None else _n(r['task_sentence']['held']), _n(s['met_within_original_tick_limit']),
                 p.get('summary', '-'), f"{_n(s['control_ticks_used'])} / {_n(s['original_tick_limit'])}", c['rounds'], _n(c['requests']),
                 ('>=' if c.get('tokens_are_lower_bound') else '') + _n(None if c['input_tokens'] is None else c['input_tokens']/1e6, 2),
                 'whole run' if c.get('scope', '').startswith('whole') else 'returned rounds', _n(c['model_seconds']), _n(t['depth_tools']), _n(t['scene_read']),
                 _n(t.get('scene_read_all')), '-' if failed is None else str(sum(failed.values())),
                 _n(m.get('closes')), _n(m.get('closes_after_which_an_object_rose')), _n(None if first is None else first*1000., 1),
                 ' '.join(f'{k}:{v}' for k, v in sorted(r['self_check_first_word'].items())) or '-']
        lines.append('| ' + ' | '.join(str(x) for x in cells) + ' |')
    return '\n'.join(lines) + '\n'


def write(runs, out):
    rows = [row(run) for run in runs]; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    data = {'schema': SCHEMA, 'host_only': True, 'rows': rows,
            'reading_notes': ['"arms home missing" is the original condition all_robot_back_to_origin; it is listed apart from the conditions about the objects',
                              '"done without arms home" (task_sentence) is the host\'s second reading: the original conditions without all_robot_back_to_origin. It stands beside the original reward and does not replace it; the model is not shown either',
                              'a run in which every condition held has no condition listed at the end',
                              '"not known" / null: the evaluation file is missing or a part of it could not be read; it does not mean nothing was left',
                              'a lone condition holds at 1 or more, a member of an either-or above 0, as in the original manager; counters are listed apart',
                              'only_arms_home_missing is null when the file does not say whether every counter stood at its number (files before v0.4.43 do not carry the triggered counters)',
                              'stale: the manager stops at the first condition of a group that fails, so a later condition keeps an older result; stale marks an entry last evaluated before the newest tick in the file',
                              'self check counts the first word the model wrote in previous_step_check; it is the model\'s own statement, not a measurement']}
    for name, text in (('comparison-table.json', json.dumps(data, indent=1, ensure_ascii=False)), ('comparison-table.md', markdown(rows))):
        target = out/name; temporary = target.with_name(name + '.tmp'); temporary.write_text(text); os.replace(temporary, target)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0]); parser.add_argument('runs', nargs='+'); parser.add_argument('--out', required=True)
    args = parser.parse_args(argv); data = write(args.runs, args.out); print(markdown(data['rows']))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Experience dataset: read the records of many task runs and turn them into experience cards.

Group: record and check. Feeds the all-runs memory switch (``--todos-run-memory-hindsight``), which stays gated in
``robodojo_generic/memory_modes.py`` until the serving side is finished. This tool only builds the dataset.

Rules decided by the user on 2026-11-12, enforced here and written into every manifest:

1. Outcomes: a card may only say what the model itself was given during the run -- its own reports, its tool calls and
   the results returned to it (``public/history/round-NNNN.json``). Host-private files (``private-*``) are never opened,
   so no offline score and no simulator-internal state can enter the dataset.
2. Coordinates: cards carry no scene coordinates. A card of kind ``coordinates`` may exist only for simulator-direct-read
   runs; ``select`` never hands one to a sensor-only run. Robot readings (finger opening, joint names, control ticks) are
   properties of the robot, not of the scene, and are allowed.
3. Sources: ``robot_self``, ``tool_use``, ``grasp`` and ``scene_recognition`` may draw on every task run;
   ``task_procedure`` only on runs of the same task with a different layout, and is labelled as such.

Built in this version: ``tool_use`` and ``robot_self``. The other categories are declared (so ``select`` already
applies their rules) but no card is produced for them yet.

Usage:
  experience_extract.py build  --root <generic run root> --out <experience root> [--name N] [--since 0.4.0]
  experience_extract.py select --dataset <dir> --robot b601 --mode sensor_only --task T --layout L [--tools a,b]
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import statistics
import sys
import time
import uuid
from pathlib import Path

SCHEMA = 'zoetic.experience.v1'
RULES = {
    'outcomes': 'model_visible_only: public/history reports, tool calls and returned results; private-* files are never read; no offline score',
    'coordinates': 'no scene coordinates in cards; kind=coordinates cards only for sim_direct_read / sim_direct_read_plus_source runs',
    'sources': 'robot_self, tool_use, grasp, scene_recognition: all task runs; task_procedure: same task, different layout, labelled',
    'decided': 'user, 2026-11-12'}
CATEGORIES = {
    'robot_self': {'zh': '机器人自身', 'sources': 'all_runs', 'built': True},
    'tool_use': {'zh': '工具使用', 'sources': 'all_runs', 'built': True},
    'grasp': {'zh': '抓取', 'sources': 'all_runs', 'built': False},
    'scene_recognition': {'zh': '场景识别', 'sources': 'all_runs', 'built': False},
    'task_procedure': {'zh': '任务流程', 'sources': 'same_task_other_layout', 'built': False},
    'coordinates': {'zh': '具体坐标和尺寸', 'sources': 'same_task_other_layout', 'built': False}}
DIRECT_READ = ('sim_direct_read', 'sim_direct_read_plus_source')
MODEL_DRIVEN = ('formal', 'smoke')
MOVES = ('move_pose', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose', 'carry_to')
LOOK = ('reach_map', 'observe', 'geometry_query', 'scene_truth', 'align_plan')
ROBOT_ZH = {'b601': 'B601', 'arx_x5': 'ARX X5'}


# --- reading task runs -----------------------------------------------------------------------------------------------
def load(path, default=None):
    try: return json.loads(Path(path).read_text())
    except (OSError, ValueError): return default


def information_mode(config):
    if config.get('scene_truth_todos'): return 'sim_direct_read_plus_source'
    if config.get('privileged_scene_info'): return 'sim_direct_read'
    return 'sensor_only'


def release_key(release):
    """'0.4.10' -> (0, 4, 10); None or unparsable -> () which sorts before every release."""
    numbers = re.findall(r'\d+', str(release or '').split('-')[0])
    return tuple(int(n) for n in numbers[:3])


def public_file(path):
    """Guard for rule 1: this tool opens nothing whose path has a host-private component."""
    if any(part.startswith('private') for part in Path(path).parts): raise PermissionError(f'host-private file refused: {path}')
    return Path(path)


def run_info(run):
    run = Path(run); history = run / 'public' / 'history'
    config = load(public_file(run / 'config.json'))
    if config is None or not history.is_dir(): return None
    rounds = sorted(history.glob('round-*.json'))
    if not rounds: return None
    digest = hashlib.sha256()
    for path in rounds: digest.update(path.name.encode()); digest.update(path.read_bytes())
    kind = run.name.split('-')[0]; request = load(public_file(run / 'request.json'), {}) or {}
    return {'ref': f'{run.parent.name}/{run.name}', 'task': config.get('task') or run.parent.name, 'layout_id': config.get('layout_id'),
            'robot': config.get('robot') or 'not_recorded', 'model': config.get('model') or request.get('model') or 'not_recorded',
            'harness_release': config.get('harness_release') or 'not_recorded', 'information_mode': information_mode(config),
            'toolset': config.get('toolset') or 'not_recorded', 'run_kind': kind,
            'driver': 'model' if kind in MODEL_DRIVEN else 'script',
            'memory': {'single_run_memory_hindsight': bool(config.get('single_run_memory_hindsight')),
                       'todos_run_memory_hindsight': bool(config.get('todos_run_memory_hindsight'))},
            'rounds': len(rounds), 'history_sha256': digest.hexdigest(), '_rounds': rounds}


def runs(root):
    for task in sorted(Path(root).iterdir()):
        if not task.is_dir(): continue
        for run in sorted(task.iterdir()):
            if run.is_dir() and (run / 'public' / 'history').is_dir():
                info = run_info(run)
                if info: yield info


# --- one tool result -> one event ------------------------------------------------------------------------------------
def mask(text, limit=160):
    """Short text with numbers removed, so a reason or an error never carries a position into a card."""
    text = re.sub(r'\[[^\[\]]*\d[^\[\]]*\]', '[..]', str(text))
    text = re.sub(r'action-[0-9a-f]{8,}|obs-[0-9a-f]{8,}', '<id>', text)
    text = re.sub(r'-?\d+\.\d+', '#', text)
    return text.strip().splitlines()[-1][:limit] if text.strip() else ''


def arms_of(arguments, result):
    if isinstance(arguments, dict):
        if isinstance(arguments.get('arm'), str): return [arguments['arm']]
        if isinstance(arguments.get('targets'), dict): return sorted(arguments['targets'])
    inner = ((result or {}).get('action_result') or {}).get('result') or {} if isinstance(result, dict) else {}
    if inner.get('target_arms'): return sorted(inner['target_arms'])
    return [result['arm']] if isinstance(result, dict) and isinstance(result.get('arm'), str) else []


def classify(name, result):
    """(outcome, code, facts). Outcome is one of ok, no_motion, partial, cancelled, failed, refused, skipped, empty,
    uncertain, program_error. Facts hold only counts, ticks, fractions, joint names and finger readings."""
    if not isinstance(result, dict): return 'ok', None, {}
    if result.get('skipped'):
        found = re.match(r'not executed: (\w+) (.*?)(?:;|$)', str(result.get('reason') or ''))
        cause = re.search(r'\(([\w:]+)\)', found.group(2)) if found else None
        return 'skipped', 'earlier_call_failed', {'after_tool': found.group(1) if found else None,
                                                    'after_code': cause.group(1) if cause else (mask(found.group(2), 60) if found else None)}
    if result.get('refused'):
        limit = 'queries already made since the last motion' in str(result.get('reason') or '')
        return 'refused', 'query_limit_since_last_motion' if limit else 'refused', {}
    if result.get('success') is False and result.get('code'):
        return 'refused', str(result['code']), {'field': result.get('field') or None}
    action = result.get('action_result')
    if isinstance(action, dict):
        inner = action.get('result') or {}; status = inner.get('execution_status'); code = inner.get('failure_code')
        facts = {'control_ticks': inner.get('native_actions'), 'physics_steps': inner.get('physics_steps'),
                 'state_changed': inner.get('state_changed'), 'motion_strategy': inner.get('motion_strategy')}
        line = inner.get('line_motion')
        if isinstance(line, dict):
            facts['line_path'] = line.get('path'); blocked = line.get('blocked')
            if isinstance(blocked, dict):
                facts['blocked_reason'] = blocked.get('reason')
                facts['blocked_joint'] = (blocked.get('at_block') or {}).get('joint') or blocked.get('joint')
        degraded = result.get('auto_degraded')
        if isinstance(degraded, dict) and degraded.get('attempts'):
            facts['shortened_attempts'] = len(degraded['attempts']); facts['shortened_applied_fraction'] = degraded.get('applied_fraction')
        if inner.get('partial_close_hold') is not None: facts['partial_close_hold'] = True
        if name == 'grasp_execute' and inner.get('stop_reason'): facts['stop_reason'] = str(inner['stop_reason'])[:60]
        if action.get('state') == 'cancelled' or status == 'cancelled': return 'cancelled', code, facts
        if status in ('reached', 'completed'): return 'ok', None, facts
        if status in ('planner_failed', 'plan_rejected'): return 'no_motion', code or status, facts
        if status in ('not_reached', 'aborted'): return 'partial', code or status, facts
        return 'failed', code or str(action.get('state')), facts
    if name == 'grasp_and_verify' and 'grip_state' in result:
        stages = result.get('stages') or []
        facts = {'finger_sum_m': result.get('finger_sum_m'), 'lift_requested_m': result.get('lift_requested_m'),
                 'lift_achieved_m': result.get('lift_achieved_m'), 'fingers_resisted': result.get('fingers_resisted'),
                 'physics_steps': sum(s.get('physics_steps') or 0 for s in stages if isinstance(s, dict)),
                 'thresholds_m': {k: v for k, v in (result.get('thresholds_m') or {}).items() if isinstance(v, (int, float, bool))}}
        state = result['grip_state']
        return {'holding': 'ok', 'empty': 'empty'}.get(state, 'uncertain'), state, facts
    if name == 'carry_to' and 'reached' in result:
        step = result.get('failed_step') if isinstance(result.get('failed_step'), dict) else {}
        steps = result.get('steps'); facts = {'stages': len(steps) if isinstance(steps, list) else steps, 'remaining_m': result.get('remaining_m')}
        return ('ok', None, facts) if result['reached'] else ('partial', step.get('failure_code') or step.get('execution_status') or 'not_reached', facts)
    if name == 'place_and_release':
        code = result.get('stop_reason') or mask(result.get('reason'), 60) or None
        return ('ok' if result.get('gripper_opened', result.get('released')) else 'partial'), code, {'released': bool(result.get('gripper_opened', result.get('released')))}
    if name == 'run_program':
        facts = {'tool_calls_made': result.get('tool_calls_made'), 'tool_call_limit': result.get('tool_call_limit'),
                 'physics_steps': result.get('physics_steps')}
        if result.get('termination') == 'completed': return 'ok', None, facts
        return 'program_error', mask(result.get('error') or result.get('termination'), 80), facts
    if name == 'reach_map' and isinstance(result.get('points'), list):
        points = [p for p in result['points'] if isinstance(p, dict)]
        return 'ok', None, {'points': len(points), 'points_admitted': sum(bool(p.get('admitted')) for p in points),
                            'truncated': bool(result.get('truncated')), 'cached': bool(result.get('cached'))}
    if name in ('grasp_plan', 'vision_ground', 'vision_segment', 'mark_point') and 'status' in result:
        fine = result['status'] in ('candidates', 'solved')
        return ('ok' if fine else 'empty'), None if fine else str(result['status']), {'candidates': len(result.get('candidates') or [])}
    return 'ok', None, {}


def nested(result):
    """Calls a submitted program made, as the model saw them summarised in the program result."""
    for index, call in enumerate((result or {}).get('calls') or [] if isinstance(result, dict) else []):
        if not isinstance(call, dict) or not call.get('tool'): continue
        status = call.get('execution_status'); state = call.get('grip_state')
        if status is not None: outcome = 'ok' if status in ('reached', 'completed') else 'no_motion' if status in ('planner_failed', 'plan_rejected') else 'partial'
        elif state is not None: outcome = {'holding': 'ok', 'empty': 'empty'}.get(state, 'uncertain')
        elif 'reached' in call: outcome = 'ok' if call['reached'] else 'partial'
        elif call.get('skipped') or call.get('error'): outcome = 'refused'
        else: outcome = 'ok'
        yield index, call['tool'], outcome, call.get('failure_code') or state


def events(info):
    """Every tool call of one task run, in order, as the model saw its result."""
    base = {k: info[k] for k in ('ref', 'task', 'layout_id', 'robot', 'model', 'harness_release', 'information_mode', 'driver')}
    order = 0
    for path in info['_rounds']:
        record = load(path, {}) or {}
        for index, entry in enumerate(record.get('tool_results') or []):
            if not isinstance(entry, dict) or not entry.get('name'): continue
            name, result, arguments = entry['name'], entry.get('result'), entry.get('arguments')
            outcome, code, facts = classify(name, result)
            yield dict(base, round=record.get('round'), index=index, order=order, level='top', tool=name, arms=arms_of(arguments, result),
                       outcome=outcome, code=code, facts={k: v for k, v in facts.items() if v is not None})
            order += 1
            if name == 'run_program':
                for sub, tool, sub_outcome, sub_code in nested(result):
                    yield dict(base, round=record.get('round'), index=index, sub_index=sub, order=order, level='in_program', tool=tool,
                               arms=[], outcome=sub_outcome, code=sub_code, facts={})
                    order += 1


# --- statistics ------------------------------------------------------------------------------------------------------
def share(part, whole): return f'{round(100 * part / whole)}%' if whole else 'n/a'


def spread(values):
    values = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not values: return None
    return {'n': len(values), 'median': statistics.median(values), 'p90': values[min(len(values) - 1, int(.9 * len(values)))], 'max': values[-1]}


def evidence(rows):
    by = lambda key: dict(collections.Counter(str(r[key]) for r in rows).most_common())
    refs = sorted({r['ref'] for r in rows}); releases = sorted({r['harness_release'] for r in rows}, key=release_key)
    examples = []
    for row in rows:
        if len(examples) >= 5: break
        if row['outcome'] != 'ok' and row['ref'] not in {e['run'] for e in examples}:
            examples.append({'run': row['ref'], 'round': row['round'], 'call_index': row['index'], 'code': row['code']})
    return {'events': len(rows), 'task_runs': len(refs), 'tasks': sorted({r['task'] for r in rows}), 'harness_releases': by('harness_release'),
            'last_seen_release': releases[-1] if releases else None, 'information_modes': by('information_mode'), 'models': by('model'),
            'source_runs': refs, 'examples': examples, 'basis': 'results returned to the model during the run'}


def recoveries(rows):
    """After a move that did not reach its target: the next move of the same arm in the same task run.
    Top-level calls only (a program's inner calls carry no arm)."""
    out = collections.defaultdict(lambda: {'n': 0, 'next_ok': 0, 'looked_first': 0, 'looked_ok': 0, 'not_looked_ok': 0,
                                           'no_later_move': 0, 'next_tools': collections.Counter(), 'next_tool_ok': collections.Counter()})
    per_run = collections.defaultdict(list)
    for row in rows:
        if row['level'] == 'top': per_run[row['ref']].append(row)
    for sequence in per_run.values():
        sequence.sort(key=lambda r: r['order'])
        for position, row in enumerate(sequence):
            if row['tool'] not in MOVES or row['outcome'] in ('ok', 'skipped', 'refused') or len(row['arms']) != 1: continue
            arm = row['arms'][0]; item = out[row['code'] or row['outcome']]; item['n'] += 1; looked = False
            for later in sequence[position + 1:]:
                if later['outcome'] == 'skipped': continue
                if later['tool'] in LOOK and (not later['arms'] or arm in later['arms']): looked = True
                if later['tool'] in MOVES and arm in later['arms']:
                    fine = later['outcome'] == 'ok'; item['next_ok'] += fine; item['next_tools'][later['tool']] += 1
                    item['next_tool_ok'][later['tool']] += fine
                    item['looked_first'] += looked; item['looked_ok' if looked else 'not_looked_ok'] += fine
                    break
            else: item['no_later_move'] += 1
    return out


# --- cards -----------------------------------------------------------------------------------------------------------
def card(category, robot, slug, title_en, title_zh, text_en, text_zh, rows, data, tools=()):
    return {'id': f'{category}/{robot}/{slug}', 'category': category, 'category_zh': CATEGORIES[category]['zh'], 'kind': 'method',
            'contains_scene_coordinates': False, 'applies_to': {'robot': robot, 'tools': sorted(tools)},
            'title_en': title_en, 'title_zh': title_zh, 'text_en': [t for t in text_en if t], 'text_zh': [t for t in text_zh if t],
            'evidence': evidence(rows), 'data': data}


def tool_card(robot, tool, rows, recover):
    total = len(rows); outcomes = collections.Counter(r['outcome'] for r in rows)
    codes = collections.Counter(r['code'] for r in rows if r['code'] and r['outcome'] != 'ok')
    endings = collections.Counter(r['code'] for r in rows if r['code'] and r['outcome'] == 'ok')
    ran = [r for r in rows if r['outcome'] not in ('skipped', 'refused')]; ok = outcomes['ok']
    ticks = spread(r['facts'].get('control_ticks') for r in ran); steps = spread(r['facts'].get('physics_steps') for r in ran)
    moved = collections.defaultdict(lambda: [0, 0])
    for row in ran:
        if row['code'] and isinstance(row['facts'].get('state_changed'), bool):
            moved[row['code']][0] += row['facts']['state_changed']; moved[row['code']][1] += 1
    en = [f'{tool}: {total} calls in {len({r["ref"] for r in rows})} task runs. Executed {len(ran)}; of those {share(ok, len(ran))} reported no failure ({ok}).']
    zh = [f'{tool}：{len({r["ref"] for r in rows})} 次任务运行里调用 {total} 次。实际执行 {len(ran)} 次，其中 {share(ok, len(ran))}（{ok} 次）没有报告失败。']
    if tool == 'grasp_and_verify':
        en.append('"No failure" here means the tool reported holding from the finger readings; that alone is not proof of a grasp.')
        zh.append('这里"没有报告失败"指工具按手指读数报告 holding；单凭这个不能证明抓住了。')
    if endings:
        en.append('How the successful calls ended: ' + ', '.join(f'{c} {n}' for c, n in endings.most_common(4)) + '.')
        zh.append('成功的调用是怎么结束的：' + '、'.join(f'{c} {n} 次' for c, n in endings.most_common(4)) + '。')
    listed = [(code, n) for code, n in codes.most_common(8) if code != 'earlier_call_failed']
    for code, n in listed:
        some, known = moved.get(code, (0, 0))
        motion_en = f'; the robot had moved in {some} of {known}' if known else ''
        motion_zh = f'；其中 {some}/{known} 次机器人已经动了' if known else ''
        en.append(f'  {code}: {n} times{motion_en}.'); zh.append(f'  {code}：{n} 次{motion_zh}。')
    if outcomes['skipped']:
        en.append(f'Not executed {outcomes["skipped"]} times because an earlier call in the same reply had failed.')
        zh.append(f'有 {outcomes["skipped"]} 次没有执行，因为同一次回复里排在前面的调用失败了。')
    if ticks:
        en.append(f'Cost when executed: median {ticks["median"]:g} control ticks, 90% within {ticks["p90"]:g}, most {ticks["max"]:g}.')
        zh.append(f'执行一次的开销：中位数 {ticks["median"]:g} 个控制步，90% 在 {ticks["p90"]:g} 以内，最多 {ticks["max"]:g}。')
    elif steps and steps['max']:
        en.append(f'Cost when executed: median {steps["median"]:g} physics steps, 90% within {steps["p90"]:g}.')
        zh.append(f'执行一次的开销：中位数 {steps["median"]:g} 个物理步，90% 在 {steps["p90"]:g} 以内。')
    data = {'calls': total, 'executed': len(ran), 'outcomes': dict(outcomes), 'codes': dict(codes), 'control_ticks': ticks, 'physics_steps': steps,
            'robot_moved_by_code': {k: {'moved': v[0], 'known': v[1]} for k, v in moved.items()}, 'successful_endings': dict(endings)}
    return card('tool_use', robot, tool, f'How {tool} behaves', f'{tool} 的实际表现', en, zh, rows, data, tools=[tool])


def after_failure_card(robot, rows, recover, least=10):
    """One card: what the same arm did next after a move that did not reach its target, and how that went."""
    en, zh, data, used = [], [], {}, []
    for code, item in sorted(recover.items(), key=lambda kv: -kv[1]['n']):
        if item['n'] < least: continue
        tried = item['n'] - item['no_later_move']; without = tried - item['looked_first']
        data[code] = {'n': item['n'], 'later_move': tried, 'next_move_ok': item['next_ok'], 'looked_first': item['looked_first'],
                      'looked_first_ok': item['looked_ok'], 'not_looked_ok': item['not_looked_ok'],
                      'next_tools': dict(item['next_tools']), 'next_tool_ok': dict(item['next_tool_ok'])}
        best = ', '.join(f'{t} {item["next_tool_ok"][t]}/{c}' for t, c in item['next_tools'].most_common(3))
        en.append(f'After {code} ({item["n"]} cases): the same arm moved again in {tried}; that next move reported no failure in {share(item["next_ok"], tried)}. By tool (ok/tried): {best}.')
        zh.append(f'{code} 之后（{item["n"]} 例）：同一条臂之后又移动的有 {tried} 例，下一次移动没有报告失败的占 {share(item["next_ok"], tried)}。按工具（成功/尝试）：{best}。')
        if item['looked_first'] >= least and without >= least:
            en.append(f'  With a look first (reach_map / observe / geometry query): {share(item["looked_ok"], item["looked_first"])} of {item["looked_first"]}; without: {share(item["not_looked_ok"], without)} of {without}.')
            zh.append(f'  先查再动（reach_map / observe / 几何查询）：{item["looked_first"]} 例里 {share(item["looked_ok"], item["looked_first"])} 成功；不查直接动：{without} 例里 {share(item["not_looked_ok"], without)} 成功。')
    if not data: return None
    used = [r for r in rows if r['level'] == 'top' and r['tool'] in MOVES and (r['code'] or r['outcome']) in data and r['outcome'] != 'ok']
    en.append('Counted over calls the model made directly; moves inside a submitted program are not included (their arm is not in the summary).')
    zh.append('只统计模型直接发出的调用；模型提交的程序里的移动不在内（摘要里没有写是哪条臂）。')
    return card('tool_use', robot, 'after-a-failed-move', 'After a move that did not reach its target', '移动没到位之后，下一步怎么样', en, zh, used, data, tools=MOVES)


def robot_cards(robot, rows):
    out = []; name = ROBOT_ZH.get(robot, robot)
    atoms = [r for r in rows if r['tool'] in ('move_pose', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose')
             and r['outcome'] not in ('skipped', 'refused')]
    if atoms:
        outcomes = collections.Counter(r['outcome'] for r in atoms); codes = collections.Counter(r['code'] for r in atoms if r['code'])
        joints = collections.Counter((r['facts'].get('blocked_reason'), r['facts'].get('blocked_joint')) for r in atoms if r['facts'].get('blocked_reason'))
        short = [r for r in atoms if r['facts'].get('shortened_attempts')]
        short_ok = sum(r['facts'].get('shortened_applied_fraction') is not None for r in short)
        en = [f'Arm moves on {robot}: {len(atoms)} executed. Reached the target {share(outcomes["ok"], len(atoms))}; no motion at all (no joint solution or plan rejected) {share(outcomes["no_motion"], len(atoms))}; stopped part-way {share(outcomes["partial"], len(atoms))}.',
              'Most frequent reasons: ' + ', '.join(f'{c} {n}' for c, n in codes.most_common(6)) + '.' if codes else '']
        zh = [f'{name} 的手臂移动：实际执行 {len(atoms)} 次。到达目标 {share(outcomes["ok"], len(atoms))}；完全没动（无关节解或规划被拒）{share(outcomes["no_motion"], len(atoms))}；走到一半停下 {share(outcomes["partial"], len(atoms))}。',
              '最常见的原因：' + '、'.join(f'{c} {n} 次' for c, n in codes.most_common(6)) + '。' if codes else '']
        if joints:
            listed = ', '.join(f'{reason} at {joint or "unnamed joint"} {n}' for (reason, joint), n in joints.most_common(5))
            en.append(f'Straight-line moves blocked by the arm itself: {listed}.')
            zh.append('直线移动被手臂自身挡住的情况：' + '、'.join(f'{reason}（{joint or "未注明关节"}）{n} 次' for (reason, joint), n in joints.most_common(5)) + '。')
        if short:
            en.append(f'A translation that had no solution was retried shorter {len(short)} times; a shorter version was applied in {short_ok}.')
            zh.append(f'平移无解时自动缩短重试 {len(short)} 次，其中 {short_ok} 次按缩短后的距离执行了。')
        out.append(card('robot_self', robot, 'arm-moves', f'{robot}: how arm moves end', f'{name}：手臂移动的结果分布', en, zh, atoms,
                        {'executed': len(atoms), 'outcomes': dict(outcomes), 'codes': dict(codes),
                         'blocked': [{'reason': k[0], 'joint': k[1], 'n': n} for k, n in joints.most_common()],
                         'shortened_retries': {'n': len(short), 'applied': short_ok}},
                        tools=sorted({r['tool'] for r in atoms})))
    grips = [r for r in rows if r['tool'] == 'grasp_and_verify' and r['level'] == 'top' and r['code']]
    closes = [r for r in rows if r['tool'] == 'set_gripper' and r['outcome'] not in ('skipped', 'refused')]
    if grips or closes:
        en, zh, data = [], [], {}
        if closes:
            codes = collections.Counter(r['code'] or 'reached' for r in closes); stalled = codes['gripper_stalled_before_target']
            en.append(f'set_gripper on {robot}: {len(closes)} executed; fingers reached the commanded opening {share(codes["reached"], len(closes))}; stopped before it (gripper_stalled_before_target) {share(stalled, len(closes))} ({stalled}).')
            zh.append(f'{name} 的 set_gripper：执行 {len(closes)} 次；手指到达指令开度 {share(codes["reached"], len(closes))}；没到就停住（gripper_stalled_before_target）{share(stalled, len(closes))}（{stalled} 次）。')
            data['set_gripper'] = dict(codes)
        if grips:
            states = collections.Counter(r['code'] for r in grips); data['grasp_and_verify'] = {'states': dict(states), 'finger_sum_m': {}}
            en.append(f'grasp_and_verify on {robot}: {len(grips)} completed; reported ' + ', '.join(f'{s} {n}' for s, n in states.most_common()) + '.')
            zh.append(f'{name} 的 grasp_and_verify：完成 {len(grips)} 次；报告 ' + '、'.join(f'{s} {n} 次' for s, n in states.most_common()) + '。')
            for state, _ in states.most_common():
                sums = spread(r['facts'].get('finger_sum_m') for r in grips if r['code'] == state)
                if not sums: continue
                data['grasp_and_verify']['finger_sum_m'][state] = sums
                en.append(f'  {state}: finger opening sum median {1000 * sums["median"]:.1f} mm, largest {1000 * sums["max"]:.1f} mm (n={sums["n"]}).')
                zh.append(f'  {state}：两指开度之和中位数 {1000 * sums["median"]:.1f} 毫米，最大 {1000 * sums["max"]:.1f} 毫米（{sums["n"]} 例）。')
            en.append('These are finger readings after closing and lifting; the tool itself states that they are not proof of a grasp.')
            zh.append('以上是闭合并抬起后的手指读数；工具自己的说明是：读数不能单独证明抓住了。')
        out.append(card('robot_self', robot, 'gripper', f'{robot}: gripper readings', f'{name}：夹爪读数', en, zh, grips + closes, data,
                        tools=sorted({r['tool'] for r in grips + closes})))
    skipped = [r for r in rows if r['outcome'] == 'skipped']; limits = [r for r in rows if r['code'] == 'query_limit_since_last_motion']
    if skipped or limits:
        causes = collections.Counter((r['facts'].get('after_tool'), r['facts'].get('after_code')) for r in skipped)
        en = [f'Calls not executed because an earlier call in the same reply failed: {len(skipped)}. Most common earlier failure: ' +
              ', '.join(f'{t} {c} ({n})' for (t, c), n in causes.most_common(4)) + '.' if skipped else '',
              f'Queries refused because too many were made without moving in between: {len(limits)}.' if limits else '']
        zh = [f'因为同一次回复里前面的调用失败而没有执行的调用：{len(skipped)} 次。前面最常见的失败：' +
              '、'.join(f'{t} {c}（{n} 次）' for (t, c), n in causes.most_common(4)) + '。' if skipped else '',
              f'两次移动之间查询太多而被拒绝：{len(limits)} 次。' if limits else '']
        out.append(card('tool_use', robot, 'calls-in-one-reply', 'Several calls in one reply', '一次回复里放多个调用', en, zh, skipped + limits,
                        {'skipped': len(skipped), 'skipped_after': [{'tool': k[0], 'code': k[1], 'n': n} for k, n in causes.most_common()],
                         'query_limit_refusals': len(limits)}))
    return out


def build_cards(rows, min_calls=20):
    cards = []
    for robot in sorted({r['robot'] for r in rows}):
        mine = [r for r in rows if r['robot'] == robot]; recover = recoveries(mine)
        by_tool = collections.defaultdict(list)
        for row in mine: by_tool[row['tool']].append(row)
        for tool in sorted(by_tool):
            if len(by_tool[tool]) >= min_calls: cards.append(tool_card(robot, tool, by_tool[tool], recover))
        cards.extend(c for c in [after_failure_card(robot, mine, recover)] if c)
        cards.extend(robot_cards(robot, mine))
    for item in cards: check_card(item)
    return cards


def numbers_in(value):
    if isinstance(value, dict): return any(numbers_in(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        plain = [v for v in value if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return len(plain) >= 2 or any(numbers_in(v) for v in value)
    return False


def check_card(item):
    """Rule 2: a card that is not of kind 'coordinates' holds no number vector and no bracketed numbers in its text."""
    if item['kind'] == 'coordinates': return
    if numbers_in(item['data']): raise ValueError(f'{item["id"]}: number vector in data')
    for line in item['text_en'] + item['text_zh']:
        if re.search(r'\[\s*-?\d+(\.\d+)?\s*,', line): raise ValueError(f'{item["id"]}: number vector in text: {line[:80]}')


# --- who may get which card ------------------------------------------------------------------------------------------
def select(cards, robot, mode, task=None, layout_id=None, tools=None, sources=None):
    """Cards a task run may receive, and the ones held back with the reason. ``sources`` maps run ref -> source row
    (needed only for task_procedure / coordinates cards, whose source runs must be the same task with another layout)."""
    kept, held = [], []
    for item in cards:
        rule = CATEGORIES[item['category']]['sources']; reason = None
        if item['applies_to']['robot'] != robot: reason = 'other robot'
        elif (item['kind'] == 'coordinates' or item.get('contains_scene_coordinates')) and mode not in DIRECT_READ:
            reason = 'scene coordinates are not given to a sensor-only run'
        elif tools is not None and item['applies_to']['tools'] and not set(item['applies_to']['tools']) & set(tools):
            reason = 'none of its tools is enabled in this run'
        elif rule == 'same_task_other_layout':
            rows = [(sources or {}).get(ref) for ref in item['evidence']['source_runs']]
            if any(row is None for row in rows): reason = 'source runs unknown'
            elif any(row['task'] != task for row in rows): reason = 'comes from another task'
            elif any(row['layout_id'] == layout_id for row in rows): reason = 'comes from the same layout'
        (held.append({'id': item['id'], 'reason': reason}) if reason else kept.append(item))
    return kept, held


# --- writing ---------------------------------------------------------------------------------------------------------
def write(path, data):
    """Unique temporary file + replace: the data container's FUSE mount ignores O_TRUNC, so nothing is rewritten in place."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = data.encode() if isinstance(data, str) else data; tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex[:8] + '.tmp')
    try:
        with open(tmp, 'xb') as handle: handle.write(data); handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True); raise


def markdown(cards, manifest, language):
    zh = language == 'zh'; lines = ['# 经验卡片' if zh else '# Experience cards', '']
    lines += [f'- 数据集：{manifest["name"]}；来自 {manifest["counts"]["task_runs_for_cards"]} 次任务运行、{manifest["counts"]["events_for_cards"]} 次工具调用'
              if zh else f'- Dataset {manifest["name"]}: {manifest["counts"]["task_runs_for_cards"]} task runs, {manifest["counts"]["events_for_cards"]} tool calls',
              '- 只含模型当时自己拿到的结果，不含离线评分；不含场景坐标' if zh else '- Only results the model itself received during those runs; no offline score; no scene coordinates',
              '- 这些是统计到的事实，不是规定；harness 版本变了以后可能不再成立' if zh else '- These are observed counts, not rules; they may stop holding after a harness change', '']
    for category in CATEGORIES:
        mine = [c for c in cards if c['category'] == category]
        if not mine: continue
        lines += [f'## {CATEGORIES[category]["zh"]}' if zh else f'## {category}', '']
        for item in mine:
            proof = item['evidence']
            lines += [f'### {item["title_zh"] if zh else item["title_en"]}', ''] + (item['text_zh'] if zh else item['text_en']) + ['']
            lines += [(f'来源：{proof["task_runs"]} 次任务运行，{len(proof["tasks"])} 个任务；最后见于 harness {proof["last_seen_release"]}。' if zh else
                       f'Source: {proof["task_runs"]} task runs, {len(proof["tasks"])} tasks; last seen in harness {proof["last_seen_release"]}. Card id: {item["id"]}'), '']
    return '\n'.join(lines).replace('\n  ', '\n- ') + '\n'


def build(root, out, name=None, since=None, drivers=('model',), write_files=True):
    """Scan the task runs under ``root`` and write one dataset folder under ``out``. Returns the manifest."""
    sources, rows = [], []
    for info in runs(root):
        mine = list(events(info)); info = {k: v for k, v in info.items() if not k.startswith('_')}
        info['events'] = len(mine)
        info['used_for_cards'] = (info['driver'] in drivers and info['harness_release'] != 'not_recorded' and info['robot'] != 'not_recorded'
                                  and (since is None or release_key(info['harness_release']) >= release_key(since)))
        sources.append(info); rows.extend(dict(row, used_for_cards=info['used_for_cards']) for row in mine)
    used = [row for row in rows if row['used_for_cards']]
    cards = build_cards(used)
    digest = hashlib.sha256(json.dumps([[s['ref'], s['history_sha256']] for s in sources], sort_keys=True).encode()).hexdigest()
    name = name or f'exp-{time.strftime("%Y%m%d")}-{digest[:8]}'
    manifest = {'schema': SCHEMA, 'name': name, 'generated_unix_s': time.time(), 'root': str(root), 'rules': RULES,
                'categories': CATEGORIES, 'card_filter': {'since_release': since, 'drivers': list(drivers),
                                                          'note': 'task runs without a recorded harness release or robot are listed in sources but not used for cards'},
                'counts': {'task_runs_scanned': len(sources), 'task_runs_for_cards': sum(s['used_for_cards'] for s in sources),
                           'events': len(rows), 'events_for_cards': len(used), 'cards': len(cards),
                           'cards_by_category': dict(collections.Counter(c['category'] for c in cards))},
                'sources_sha256': digest,
                'not_included': ['offline score and every other host-private file', 'scene coordinates', 'model-internal reasoning',
                                 'arguments and results of calls made inside a submitted program (only the summary the model saw)'],
                'files': ['manifest.json', 'sources.json', 'events.jsonl.gz', 'cards.json', 'cards.zh.md', 'for-model/INDEX.md', 'for-model/<card>.md']}
    if write_files:
        folder = Path(out) / name
        write(folder / 'sources.json', json.dumps(sources, indent=1, ensure_ascii=False))
        write(folder / 'events.jsonl.gz', gzip.compress(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode(), mtime=0))
        write(folder / 'cards.json', json.dumps(cards, indent=1, ensure_ascii=False))
        write(folder / 'cards.zh.md', markdown(cards, manifest, 'zh'))
        index = ['# Experience from earlier task runs', '', 'Observed counts from earlier task runs of this harness. They are not rules and not proof about the current scene.', '']
        for item in cards:
            file = item['id'].replace('/', '--') + '.md'
            index.append(f'- {file}: {item["title_en"]} ({item["evidence"]["events"]} calls, {item["evidence"]["task_runs"]} task runs)')
            write(folder / 'for-model' / file, markdown([item], manifest, 'en'))
        write(folder / 'for-model' / 'INDEX.md', '\n'.join(index) + '\n')
        write(folder / 'manifest.json', json.dumps(manifest, indent=1, ensure_ascii=False))
    return manifest, cards, sources


def container_path(path):
    """Persistent experiment data goes to the Test container only (AGENTS.md storage rule); no fallback."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import isaac_storage
    return isaac_storage.require_data_path(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0]); sub = parser.add_subparsers(dest='command', required=True)
    make = sub.add_parser('build'); make.add_argument('--root', required=True); make.add_argument('--out', required=True)
    make.add_argument('--name'); make.add_argument('--since', help='only task runs of this harness release or later feed the cards')
    make.add_argument('--include-scripted', action='store_true', help='also use bench / acceptance runs (scripted calls) for cards')
    make.add_argument('--outside-container', action='store_true', help='tests only: allow an output folder outside the Test container')
    pick = sub.add_parser('select'); pick.add_argument('--dataset', required=True); pick.add_argument('--robot', required=True)
    pick.add_argument('--mode', required=True, choices=('sensor_only',) + DIRECT_READ); pick.add_argument('--task'); pick.add_argument('--layout', type=int)
    pick.add_argument('--tools')
    args = parser.parse_args(argv)
    if args.command == 'build':
        out = Path(args.out) if args.outside_container else container_path(args.out)
        manifest, cards, _ = build(args.root, out, args.name, args.since, ('model', 'script') if args.include_scripted else ('model',))
        print(json.dumps({'dataset': str(out / manifest['name']), **manifest['counts']}, indent=1, ensure_ascii=False))
    else:
        folder = Path(args.dataset); cards = load(folder / 'cards.json', []); sources = {s['ref']: s for s in load(folder / 'sources.json', [])}
        kept, held = select(cards, args.robot, args.mode, args.task, args.layout, args.tools.split(',') if args.tools else None, sources)
        print(json.dumps({'given': [c['id'] for c in kept], 'held_back': held}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()

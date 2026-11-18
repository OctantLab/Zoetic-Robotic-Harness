#!/usr/bin/env python3
"""Experience records: one record per analysis round, in the eight parts the user set (2026-11-15).

Group: record and check (experience library). Reads what a finished task run already recorded and joins it into
records a person or a summarising model can read without opening ten files:

  1 situation      what the model was looking at: observation, robot readings, what it said it saw
  2 task           the task sentence
  3 subtask        what the model said it would do next (its own words) and the kinds of tool it used
  4 target_state   the state of the thing being worked on, and the state the model wanted afterwards
  5 constraints    what limited the step: the model's stated uncertainty, steps left, blocks the tools reported
  6 motion         how the robot moved: every primitive action with the measured start, end, steps and outcome
  7 execution      how it was carried out: every tool call in order, with arguments and the result in brief
  8 effect         what was measured on the spot, the observation afterwards, and what the model said next round

Anything a run did not record is written as a gap with the reason (``gaps``), never filled in. What does not fit the
eight parts goes under ``unplaced`` (cost of the round, pointers to the program source and per-step traces).

Every block says where it came from:
  seen_by_model    the model was given it or wrote it
  seen_by_program  a program the model submitted received it while it ran (the full result of a call the program made).
                   The model itself was given only the short line under ``model_received`` and whatever the program
                   returned or printed (v0.4.46; until v0.4.45 these results were filed under seen_by_model)
  robot_recorded   the robot / host recorded it; the model did not look at it (receipts, per-step traces, timing)
  after_last_model_input   (v0.4.50) a direct call of a round after which no model input was sent: the run ended, so the
                   host prepared the result and no model ever received it
  delivery_not_known       (v0.4.50) a direct call of the last round of a run that has no model-attempts.json: whether a
                   later model input was sent cannot be told from the public record

Since v0.4.50 (Codex review of v0.4.49, item 11) "the model was given it" is decided from what was sent afterwards, not
assumed. Every call carries ``to_model`` = {state: sent | not_sent | not_known, evidence}: sent when a later model input
exists (the next round's recorded prompt in ledger/, a next history round, or model-attempts.json naming the next round
as started), not_sent when model-attempts.json shows no later round was started. A call made inside a program also
carries ``model_line_prepared`` (the host's one-line summary), and ``returned_by_program``: result fields that the
program itself put in its returned result or log, found by the same field name and the same value, with where they were
found (the sent prompt's previous_tool_results when ledger/ has it, sha256 checked; else the history record of the
program's return). When sent, those count as given to the model; ``model_received`` stays the one-line summary and is
None when the round's feedback was never sent. ``effect.measured_after_last_model_input`` and
``effect.measured_delivery_not_known`` list what the host prepared and no model received / may have received.

Files read (allow-list; nothing else is opened, and no path with a ``private`` component):
  config.json, task-instruction.json, public/history/round-*.json, public/observations/<id>/packet.json,
  receipts/action-*.json, program-runs/<id>/record.json, ledger/round-*.json (token and request counts, and since v0.4.50
  the prompt the host sent, ledger/texts/<sha256>.txt), model-attempts.json (since v0.4.50: which rounds were started).
``trial-report.json`` is not read: it carries the offline evaluation.

Coordinates are left out (user, 2026-11-15: the experience is to guide how another model thinks about and solves a
step, not to carry positions): poses, positions and pixel lists become a mark, coordinate tuples in the model's own
sentences too. What stays is relative and scalar: how far and how much upward an arm moved, finger opening, steps,
outcomes. ``--keep-coordinates`` keeps everything; the exact values are always still in the run's own files, which every
record points to.

Since v0.4.32 (after the v0.4.31 review): fields are cleaned by name (position, pose, point, pixel, x/y/z, ..._z_m), free text
by COORDINATES in experience_library.py ("z approximately 0.7655 m", "y near -0.188 m", "(0.1, 0.2, 0.3)", 1.2e-1). What
the script cannot judge (a number next to an axis letter or a position word, a metre value to the millimetre) is kept and
the record says so: ``coordinate_scrub`` is clean | scrubbed | needs_review (| not_applied with --keep-coordinates),
``coordinate_scrub_found`` lists the fields, and ``contains_scene_coordinates`` is False only for clean or scrubbed (None for
needs_review, True when kept). Program text (run_program source, compute expressions and bindings) is left out whatever
the outcome of the call, with a pointer to the raw text. Receipts are joined to calls by the action_id their results name;
the control-step count is used only for receipts no result names, and as a cross-check. Round numbers are those in the
history file names.

With ``--self-check-report`` on in a task run, the model's report names the target, its state and whether its own
criterion of the round before was met; the records then carry those instead of gaps.

After a task run the worker writes ``<run>/experience-records/`` by itself (launcher switch ``--no-experience-records``).

Usage:
  experience_records.py build --run <run dir> [--run ...] --out <dir> [--keep-coordinates]
        writes <out>/<task>/<run>/records.jsonl and records.zh.md (the output folder must be in the Test container)
"""
import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experience_extract import container_path, public_file, write as write_file
from experience_library import COORDINATE_HINT, COORDINATES

SCHEMA = 'zoetic.experience.record.v1'
TICK_S = 0.04
ALLOWED = ('config.json', 'task-instruction.json', 'public/history/', 'public/observations/', 'receipts/', 'program-runs/', 'ledger/',
           'model-attempts.json')
SEEN_BY_MODEL, SEEN_BY_PROGRAM, AFTER_LAST, NOT_KNOWN = 'seen_by_model', 'seen_by_program', 'after_last_model_input', 'delivery_not_known'
KIND = {'grasp_and_verify': '夹取', 'surface_pinch': '夹取', 'carry_to': '搬运', 'place_and_release': '放下', 'observe': '观察',
        'move_pose': '移动', 'move_to': '移动', 'rotate_wrist': '转手腕', 'rotate_pitch': '转手腕', 'set_gripper': '开合夹爪',
        'recover_pose': '回到之前或原位', 'wait_ticks': '等待', 'end_turn': '结束回合', 'finish_episode': '声明结束',
        'mark_point': '量图', 'geometry_query': '量图', 'align_plan': '量图', 'compute': '计算', 'scene_truth': '查空间坐标', 'scene_read': '查空间坐标',
        'vision_ground': '找物体', 'vision_segment': '找物体', 'grasp_plan': '抓取规划', 'grasp_execute': '夹取', 'reach_map': '查够得着范围'}
BRIEF = ('execution_status', 'failure_code', 'failure_stage', 'reached', 'grip_state', 'lift_requested_m', 'lift_achieved_m', 'finger_sum_m',
         'holding_estimate', 'gripper_opened', 'released', 'retreated', 'remaining_m', 'error_xyz_m', 'within_tolerance', 'tolerance_m',
         'termination', 'tool_calls_made', 'skipped', 'reason', 'note', 'advice', 'claim_boundary', 'error', 'no_op', 'status')
MODE = (('scene_truth_todos', 'full_information'), ('privileged_scene_info', 'coordinates_open'))
OMITTED = '（坐标略）'
# Argument and result fields whose value is a position, pose, point or pixel, by name (v0.4.32): a number, a list or a
# dict under such a key becomes OMITTED. Names that are relative or belong to the robot itself are not touched.
COORDINATE_KEY = re.compile(r'^(?:[xyzuv]|px|py)$|(?:^|_)(?:xyz|xy|uv|[xyz])(?:_|$)|position|pose|point|pixel|world|cent(?:er|re)|bbox|corner|location|origin|region', re.I)
# The robot's own readings (lists kept as they are) and relative quantities (not taken for a coordinate by their name).
ROBOT_KEY = re.compile(r'joint|qpos|finger(?!tip)|gripper', re.I)
RELATIVE_KEY = re.compile(r'error|tolerance|tick|step|count|round|offset|standoff|clearance|retreat|lift|moved|(?:^|_)up(?:_|$)|sideways|remaining|window', re.I)
# Tools whose arguments carry program text (run_program: source; compute: expressions over named numbers).
CODE_TOOLS = {'run_program': ('source',), 'compute': ('expressions', 'bindings')}
CODE_FIELDS = ('source', 'code', 'program', 'script', 'expressions')


class Scrub:
    """Leave out coordinates, and remember what was left out and what could not be judged (v0.4.32).

    ``removed``  field paths where a coordinate field or a coordinate in a sentence was replaced by OMITTED
    ``review``   field paths whose text still has a number next to an axis letter or a position word (COORDINATE_HINT);
                 the number may be relative ("30 mm above"), so it is kept, and the record says needs_review
    Single numbers outside coordinate fields stay: finger opening, steps, how far an arm moved."""

    def __init__(self): self.removed, self.review = [], []

    def text(self, value, where):
        cleaned = COORDINATES.sub(OMITTED, value)
        if cleaned != value: self.removed.append(where)
        for hit in COORDINATE_HINT.finditer(cleaned.replace(OMITTED, '；')):       # the mark itself says 坐标
            self.review.append({'field': where, 'text': re.sub(r'\d', '#', hit.group(0))[:60]})
        return cleaned

    def __call__(self, value, where='', key=None):
        if isinstance(value, str): return self.text(value, where)
        if isinstance(value, bool) or value is None: return value
        robot_own = key is not None and bool(ROBOT_KEY.search(str(key)))
        if (key is not None and not robot_own and not RELATIVE_KEY.search(str(key)) and COORDINATE_KEY.search(str(key))
                and isinstance(value, (int, float, list, tuple, dict)) and has_number(value)):
            self.removed.append(where); return OMITTED
        if isinstance(value, (list, tuple)):
            if not robot_own and len(value) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
                self.removed.append(where); return OMITTED
            return [self(v, f'{where}[{n}]', None if robot_own else key) for n, v in enumerate(value)]
        if isinstance(value, dict): return {k: self(v, f'{where}.{k}' if where else str(k), k) for k, v in value.items()}
        return value

    def state(self):
        return 'needs_review' if self.review else 'scrubbed' if self.removed else 'clean'


def has_number(value):
    if isinstance(value, bool): return False
    if isinstance(value, (int, float)): return True
    if isinstance(value, (list, tuple)): return any(has_number(v) for v in value)
    if isinstance(value, dict): return any(has_number(v) for v in value.values())
    return False


def scrub(value):
    """Leave out coordinates (kept for callers of v0.4.31): coordinate fields by name, lists of numbers, coordinates in sentences."""
    return Scrub()(value)


def strip_code(call, history_file):
    """Program text never goes into a record, whatever the outcome of the call (v0.4.32: before, only an accepted
    run_program with a program_id was replaced). The record points to where the raw text is."""
    arguments = call.get('arguments')
    if not isinstance(arguments, dict): return
    fields = set(CODE_TOOLS.get(call['tool'], ())) | {k for k in CODE_FIELDS if isinstance(arguments.get(k), str)}
    present = [k for k in arguments if k in fields]
    if not present: return
    where = call['full_result'] if call['level'] == 'in_program' else f'{history_file} {call["full_result"]}'
    cleaned = dict(arguments)
    for k in present:
        if k == 'source' and call.get('program'): cleaned[k] = f'（程序源码见 {call["program"]["source"]}）'
        elif k == 'bindings' and isinstance(arguments[k], list):
            cleaned[k] = [{'name': b.get('name'), 'value': OMITTED} if isinstance(b, dict) else OMITTED for b in arguments[k]]
        else: cleaned[k] = f'（程序文字见 {where}.arguments.{k}）'
    call['arguments'] = cleaned
    call['code_left_out'] = present


def read(run, relative):
    """Open one file of a run, only if the allow-list names it."""
    if not relative.startswith(ALLOWED): raise PermissionError(f'not on the allow-list: {relative}')
    path = public_file(Path(run) / relative)
    return json.loads(path.read_text()) if path.is_file() else None


def brief(result):
    """The few fields of a tool result that say how the call ended."""
    if not isinstance(result, dict): return {}
    flat = dict(result)
    inner = (result.get('action_result') or {}).get('result')
    if isinstance(inner, dict): flat.update(inner)
    if isinstance(result.get('tool_result'), dict): flat.setdefault('status', result['tool_result'].get('status'))
    return {k: flat[k] for k in BRIEF if flat.get(k) is not None}


def observation_of(result):
    if not isinstance(result, dict): return None
    return result.get('observation_id') or (result.get('packet') or {}).get('observation_id')


def arm_state(packet):
    arms = ((packet or {}).get('proprioception') or {}).get('end_effectors') or {}
    return {arm: {'pose_xyz_xyzw': s.get('pose_xyz_xyzw'),
                  'finger_sum_m': round(sum(s['gripper_finger_qpos']), 5) if s.get('gripper_finger_qpos') else None,
                  'gripper_command_target': s.get('gripper_command_target')} for arm, s in arms.items()}


def images(packet):
    return {view: {kind: f.get('path') for kind, f in (camera.get('files') or {}).items()}
            for view, camera in ((packet or {}).get('cameras') or {}).items()}


def movement(receipt):
    """One primitive action as the robot measured it."""
    out = {'receipt': receipt['_file'], 'action': receipt.get('action'), 'action_id': receipt.get('action_id'),
           'arms': receipt.get('target_arms'), 'control_steps': receipt.get('native_actions'),
           'simulation_s': round((receipt.get('native_actions') or 0) * TICK_S, 3), 'strategy': receipt.get('motion_strategy'),
           'execution_status': receipt.get('execution_status'), 'failure_code': receipt.get('failure_code'),
           'failure_stage': receipt.get('failure_stage'), 'per_step_trace': (receipt.get('control_trace') or {}).get('path'), 'per_arm': {}}
    for arm in receipt.get('target_arms') or []:
        before, after = (receipt.get('before') or {}).get(arm) or {}, (receipt.get('after') or {}).get(arm) or {}
        a, b = before.get('pose_xyz_xyzw'), after.get('pose_xyz_xyzw')
        fingers = lambda s: round(sum(s['gripper_finger_qpos']), 5) if s.get('gripper_finger_qpos') else None
        out['per_arm'][arm] = {'start_pose_xyz_xyzw': a, 'end_pose_xyz_xyzw': b,
                               'moved_m': round(math.dist(a[:3], b[:3]), 4) if a and b else None,
                               'up_m': round(b[2] - a[2], 4) if a and b else None,
                               'sideways_m': round(math.hypot(b[0] - a[0], b[1] - a[1]), 4) if a and b else None,
                               'finger_sum_start_m': fingers(before), 'finger_sum_end_m': fingers(after),
                               'pose_error': ((receipt.get('arms') or {}).get(arm) or {}).get('pose_error')}
    blocked = (receipt.get('line_motion') or {}).get('blocked')
    if blocked: out['blocked'] = blocked
    return out


def action_ids(result):
    """Action IDs named anywhere in a tool result, in order of appearance (action_result.action_id, stages[].action_id, ...)."""
    found = []
    def walk(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k == 'action_id' and isinstance(v, str) and v not in found: found.append(v)
                elif k == 'action_ids' and isinstance(v, list): found.extend(i for i in v if isinstance(i, str) and i not in found)
                else: walk(v)
        elif isinstance(value, list):
            for v in value: walk(v)
    walk(result)
    return found


def delivered(call):
    """'sent' | 'not_sent' | 'not_known' (v0.4.50); a record written before v0.4.50 has no ``to_model`` and reads as sent."""
    return (call.get('to_model') or {}).get('state', 'sent')


def prepared(call):
    """What the host prepared for the model from one call: the brief of a direct call; for a call inside a program, its
    one-line summary plus the fields the program put in its own returned result or log (v0.4.50)."""
    if call.get('level') != 'in_program': return call['result_brief']
    line = call.get('model_line_prepared', call.get('model_received')) or {}
    return {**line, **{k: v['value'] for k, v in (call.get('returned_by_program') or {}).items()}}


def model_got(call):
    """What the model itself was given of one call's result: nothing when the round's feedback was not sent (v0.4.50);
    else the brief of a direct call, or for a call inside a program its one-line summary plus what the program returned."""
    return prepared(call) if delivered(call) == 'sent' else {}


def only_program(call):
    """Fields of a call made inside a program that the program received and neither the model's line nor the program's own
    returned result carries (or carries differently)."""
    if call.get('level') != 'in_program': return {}
    given = prepared(call)
    return {k: v for k, v in call['result_brief'].items() if given.get(k) != v}


def walk(value, path=''):
    """Every (path, leaf) of a JSON value."""
    if isinstance(value, dict):
        for k, v in value.items(): yield from walk(v, f'{path}.{k}' if path else str(k))
    elif isinstance(value, list):
        for n, v in enumerate(value): yield from walk(v, f'{path}[{n}]')
    else: yield path, value


def returned_fields(brief_fields, returned, where):
    """Fields of ``brief_fields`` that a program's returned value (its result and log, as sent) carries under the same
    name with the same value (v0.4.50). A number in a log line counts when it follows the field's name closely."""
    found = {}
    leaves = list(walk(returned))
    for k, v in brief_fields.items():
        if isinstance(v, (dict, list)) or v is None: continue
        hit = next((p for p, leaf in leaves if re.split(r'[.\[]', p)[-1] == k and type(leaf) is type(v) and leaf == v), None)
        if hit is None and not isinstance(v, str):
            pattern = re.compile(r'\b' + re.escape(k) + r'\b.{0,9}?' + re.escape(json.dumps(v)) + r'(?![\d.])')
            hit = next((p + ' (text)' for p, leaf in leaves if isinstance(leaf, str) and pattern.search(leaf)), None)
        if hit is not None: found[k] = {'value': v, 'found_at': f'{where}.{hit}' if hit else where}
    return found


def next_input(run, number, started):
    """Whether a model input was sent after round ``number``, and the tool results it carried when the prompt is on record."""
    ledger = read(run, f'ledger/round-{number + 1:04d}.json')
    prompt_ref = ((ledger or {}).get('host_input') or {}).get('prompt') or {}
    if ledger is not None:
        sent, where = None, f'ledger/round-{number + 1:04d}.json'
        body = None
        if prompt_ref.get('file') and str(prompt_ref['file']).startswith('texts/'):
            path = public_file(Path(run) / 'ledger' / prompt_ref['file'])
            body = path.read_bytes() if path.is_file() else None
        elif isinstance(prompt_ref.get('text'), str): body = prompt_ref['text'].encode()
        if body is not None and (not prompt_ref.get('sha256') or hashlib.sha256(body).hexdigest() == prompt_ref['sha256']):
            try: sent = json.loads(body).get('previous_tool_results')
            except (ValueError, AttributeError): sent = None
        if isinstance(sent, list):
            return {'state': 'sent', 'evidence': f'{where}: the prompt of round {number + 1} (sha256 checked)', 'sent': sent,
                    'sent_where': f'{where} prompt previous_tool_results'}
        return {'state': 'sent', 'evidence': f'{where}: round {number + 1} was asked (its prompt text is not on record)'}
    if public_file(Path(run) / 'public' / 'history' / f'round-{number + 1:04d}.json').is_file():
        return {'state': 'sent', 'evidence': f'public/history/round-{number + 1:04d}.json: round {number + 1} was asked'}
    if started is None:
        return {'state': 'not_known', 'evidence': 'no later round on record and no model-attempts.json (written since v0.4.32)'}
    if number + 1 in started:
        return {'state': 'sent', 'evidence': f'model-attempts.json: round {number + 1} was started (no reply on record)'}
    return {'state': 'not_sent', 'evidence': f'model-attempts.json: no round after {number} was started; the run ended'}


def round_number(path):
    """The round number in the history file name (round-0003.json -> 3); a gap in the numbers is kept, not renumbered."""
    match = re.fullmatch(r'round-(\d+)\.json', Path(path).name)
    return int(match.group(1)) if match else None


def calls_of(run, tool_results, delivery=None, history_file='public/history/round-?.json'):
    """Tool calls of a round in execution order; a program is followed by the calls it made. ``delivery`` is
    ``next_input`` of the round (v0.4.50; None reads as sent, the behaviour before)."""
    delivery = delivery or {'state': 'sent', 'evidence': 'not checked'}
    state = delivery['state']; to_model = {'state': state, 'evidence': delivery['evidence']}
    sent = delivery.get('sent')
    out = []
    for index, call in enumerate(tool_results or []):
        result = call.get('result') if isinstance(call.get('result'), dict) else {}
        entry = {'tool': call.get('name'), 'level': 'top', 'from': {'sent': SEEN_BY_MODEL, 'not_sent': AFTER_LAST}.get(state, NOT_KNOWN),
                 'to_model': to_model, 'arguments': call.get('arguments'), 'result_brief': brief(result),
                 'observation_after': observation_of(result), 'full_result': f'tool_results[{index}]', '_action_ids': action_ids(result)}
        inner = []
        if call.get('name') == 'run_program' and result.get('program_id'):
            entry['program'] = {'id': result['program_id'], 'source': f'program-runs/{result["program_id"]}/source.py'}
            record = read(run, f'program-runs/{result["program_id"]}/record.json') or {}
            # v0.4.46 (Codex review 2026-11-17, item 11): the full result of a call made inside a program went to the
            # program. The model was given one short line per call (program_tools._brief, in the program's own result);
            # play_stacking_toy/formal-1472187c: the program received a lift of 0.0995 m and a finger opening of 0.0565 m,
            # the model's line said only "holding". The two are now kept apart: result_brief is what the program received,
            # model_received is the model's line (None when the program result does not list it).
            # v0.4.50 (Codex review of v0.4.49, item 11): what the program put in its own result or log went to the model
            # with it (fill_egg_holder/formal-2e41dce0 round 9: lift 0.0994 m and finger opening in the next prompt's
            # previous_tool_results[0].result.result[2]); a round whose feedback was never sent gave the model nothing.
            sent_entry = sent[index] if isinstance(sent, list) and index < len(sent) and isinstance(sent[index], dict) else None
            if sent_entry is not None and (sent_entry.get('result') or {}).get('program_id') == result['program_id']:
                back = sent_entry['result']; back_where = f'{delivery["sent_where"]}[{index}].result'
            else: back = result; back_where = f'{history_file} tool_results[{index}].result'
            back = {k: back.get(k) for k in ('result', 'log') if isinstance(back, dict) and back.get(k) is not None}
            made = record.get('calls') or []; lines = result.get('calls') if isinstance(result.get('calls'), list) else []
            shift = len(made) - len(lines)                     # the program result lists the last calls only
            for k, c in enumerate(made):
                r = c.get('result') if isinstance(c.get('result'), dict) else {}
                line = lines[k - shift] if 0 <= k - shift < len(lines) else None
                line = line if isinstance(line, dict) and line.get('tool') == c.get('name') else None
                line = None if line is None else {a: b for a, b in line.items() if a != 'tool'}
                full = brief(r)
                extra = returned_fields({a: b for a, b in full.items() if (line or {}).get(a) != b}, back, back_where)
                inner.append({'tool': c.get('name'), 'level': 'in_program', 'from': SEEN_BY_PROGRAM, 'arguments': c.get('arguments'), 'result_brief': full,
                              'model_received': line if state == 'sent' else None, 'model_line_prepared': line,
                              'returned_by_program': extra, 'to_model': to_model,
                              'observation_after': observation_of(r), 'full_result': f'program-runs/{result["program_id"]}/record.json calls[{k}]',
                              '_action_ids': action_ids(r)})
            entry['observation_after'] = None        # its receipts belong to the calls it made
        out += inner + [entry] if inner else [entry]
    return out


def build(run, keep_coordinates=False):
    """All records of one task run."""
    run = Path(run); config = read(run, 'config.json'); instruction = read(run, 'task-instruction.json') or {}
    rounds = sorted((run / 'public' / 'history').glob('round-*.json'))
    history = [json.loads(public_file(p).read_text()) for p in rounds]
    receipts = []
    for path in sorted((run / 'receipts').glob('action-*.json')):
        data = json.loads(public_file(path).read_text()); data['_file'] = f'receipts/{path.name}'; receipts.append(data)
    packets = {}

    def packet(observation):
        if observation and observation not in packets: packets[observation] = read(run, f'public/observations/{observation}/packet.json')
        return packets.get(observation)

    def ticks_used(observation, allowed):
        p = packet(observation)
        return None if not p or p.get('remaining_native_control_ticks') is None else allowed - p['remaining_native_control_ticks']

    mode = next((name for key, name in MODE if config.get(key)), 'sensor_only')
    source = {'task': config.get('task'), 'run': run.name, 'layout': config.get('layout_id'), 'robot': config.get('robot'), 'mode': mode,
              'model': config.get('policy_model'), 'harness_version': config.get('harness_release'),
              'single_run_memory': bool(config.get('single_run_memory_hindsight')), 'no_task_hints': bool(config.get('clean_prompts')),
              'depth': config.get('depth_camera', True), 'toolset': config.get('toolset')}
    all_packets = [json.loads(public_file(p).read_text()) for p in sorted((run / 'public' / 'observations').glob('*/packet.json'))]
    with_ticks = [p for p in all_packets if p.get('remaining_native_control_ticks') is not None]
    allowed = max((p['remaining_native_control_ticks'] for p in with_ticks), default=None)      # the first observation still has the full allowance
    packets.update({p['observation_id']: p for p in all_packets if p.get('observation_id')})
    initial = min(all_packets, key=lambda p: p.get('sequence', 0)).get('observation_id') if all_packets else None
    # Receipts are joined to the call whose result names their action_id (v0.4.32). Only receipts no result names are
    # joined by control-step count, in order, and never past a receipt that a later call names. The count is still used
    # to cross-check an ID join: a receipt that ends after the call's own observation is listed in ``tick_mismatch``.
    numbers = [round_number(p) for p in rounds]
    attempts = read(run, 'model-attempts.json')
    started = set(attempts.get('rounds_started') or []) if isinstance(attempts, dict) else None
    per_round = [calls_of(run, item.get('tool_results'),
                          next_input(run, numbers[n] if numbers[n] is not None else n, started), f'public/history/{rounds[n].name}')
                 for n, item in enumerate(history)]
    by_id = {r.get('action_id'): n for n, r in enumerate(receipts) if r.get('action_id')}
    owner, order = {}, 0
    for calls in per_round:
        for c in calls:
            c['_order'] = order; order += 1
            for aid in c['_action_ids']:
                if aid in by_id and by_id[aid] not in owner: owner[by_id[aid]] = c['_order']
    taken, tick_mismatch, linked = set(), [], {'action_id': 0, 'ticks': 0}
    records, cursor, last_observation = [], 0, initial
    for index, item in enumerate(history):
        number = numbers[index] if numbers[index] is not None else index
        report = item.get('report') or {}; calls = per_round[index]
        ledger = read(run, f'ledger/round-{number:04d}.json') or {}
        fields = (ledger.get('host_input') or {}).get('prompt_fields') or {}
        before = fields.get('observation_id') or last_observation
        status = fields.get('run_status') or {}
        motion = []
        for c in calls:
            end = ticks_used(c['observation_after'], allowed) if allowed else None
            mine = sorted(n for n, who in owner.items() if who == c['_order'])
            for n in mine:
                tick = (receipts[n].get('sim_steps_total') or 0) / 10
                if end is not None and tick > end + 1e-6: tick_mismatch.append({'receipt': receipts[n]['_file'], 'call': f'{rounds[index].name} {c["full_result"]}'})
            by_ticks = []
            if mine:      # receipts no result names that come before this call's last named one happened during or before it
                by_ticks = [n for n in range(cursor, mine[-1]) if n not in owner and n not in taken]
                cursor = max(cursor, mine[-1] + 1)
            elif end is not None:
                while cursor < len(receipts):
                    if cursor in owner:
                        if owner[cursor] > c['_order']: break        # named by a later call: everything after it is later too
                        cursor += 1; continue
                    if cursor in taken: cursor += 1; continue
                    if (receipts[cursor].get('sim_steps_total') or 0) / 10 > end + 1e-6: break
                    by_ticks.append(cursor); cursor += 1
            chosen = sorted(set(mine) | set(by_ticks)); taken.update(chosen)
            linked['action_id'] += len(mine); linked['ticks'] += len(by_ticks)
            c['receipts'] = [receipts[n]['_file'] for n in chosen]
            c['receipts_joined_by'] = {'action_id': len(mine), 'control_steps': len(by_ticks)}
            motion += [movement(receipts[n]) for n in chosen]
            if c['observation_after']: last_observation = c['observation_after']
            del c['_order'], c['_action_ids']
        after = last_observation if any(c['observation_after'] for c in calls) else None
        following = (history[index + 1].get('report') or {}) if index + 1 < len(history) else None
        gaps = {'constraints.limits_in_force': '空缺：生效的速度、单次移动长度等限制写在系统说明里，没有逐轮存成字段'}
        off = '这次任务运行没有打开“报告加三项”（--self-check-report）'
        if not report.get('target'): gaps['target_state.object'] = f'不知道：{off}，模型没有单独写目标物是什么；见“什么情况下”里它的原话'
        if not report.get('target_state'): gaps['target_state.now'] = f'空缺：{off}，报告里没有“目标物现在的状态”这一项'
        if following is not None and not following.get('previous_step_check'):
            gaps['effect.self_verdict'] = f'空缺：{off}，模型没有对这一步给出“达到、部分达到、没达到、看不出来”的判断'
        if following is None: gaps['effect.self_verdict'] = '不知道：这是最后一轮，模型没有机会再判断这一步'
        if before is None: gaps['situation.observation'] = '不知道：这一轮开始时模型看的是哪一次拍照，记录里对不上'
        if not calls: gaps['execution'] = '这一轮模型没有发出工具调用'
        expected = (numbers[index - 1] + 1) if index and numbers[index - 1] is not None else 0
        if numbers[index] is not None and numbers[index] != expected:
            gaps['history'] = f'不知道：第 {expected} 轮到第 {numbers[index] - 1} 轮没有历史文件（public/history 里的编号不连续）'
        if calls and not motion: gaps['motion'] = '这一轮没有机器人动作（只拍照、量图或计算），或动作对不上回执'
        if following is None: gaps['effect.model_next_round'] = '不知道：这是最后一轮，模型没有再说上一步的结果'
        kinds = []
        for c in calls:
            k = KIND.get(c['tool'], c['tool'])
            if c['tool'] != 'run_program' and k not in kinds: kinds.append(k)
        record = {
            'schema': SCHEMA, 'record_id': f'{source["task"]}/{run.name}/round-{number:04d}', 'source': source,
            'situation': {'from': 'seen_by_model', 'round': number, 'observation_id': before,
                          'simulation_s': (packet(before) or {}).get('simulation_seconds'),
                          'control_steps_left': (packet(before) or {}).get('remaining_native_control_ticks'),
                          'images': images(packet(before)), 'robot': arm_state(packet(before)),
                          'model_saw': report.get('observation'), 'model_on_previous_step': report.get('previous_result')},
            'task': {'from': 'seen_by_model', 'sentence': instruction.get('instruction')},
            'subtask': {'from': 'seen_by_model', 'model_next_action': report.get('next_action'), 'model_judgement': report.get('judgement'),
                        'kinds_from_tools': kinds, 'kinds_note': '按用到的工具机械标的，不是模型自己的分法'},
            'target_state': {'from': 'seen_by_model', 'object': report.get('target') or None, 'now': report.get('target_state') or None,
                             'wanted_after': report.get('verification')},
            'constraints': {'from': 'seen_by_model', 'model_uncertainty': report.get('uncertainty'), 'model_needs': report.get('needed_information'),
                            'control_steps_left': (packet(before) or {}).get('remaining_native_control_ticks'),
                            'rounds_left': status.get('rounds_left_after_this'),
                            # the host's feedback; sent_to_model False when the round's feedback was never sent (v0.4.50)
                            'blocks_reported': [{'tool': c['tool'], **{k: prepared(c)[k] for k in ('failure_code', 'reason', 'advice', 'note', 'error') if k in prepared(c)},
                                                 **({} if delivered(c) == 'sent' else {'sent_to_model': False if delivered(c) == 'not_sent' else None})}
                                                for c in calls if any(k in prepared(c) for k in ('failure_code', 'reason', 'error'))],
                            'limits_in_force': None},
            'motion': {'from': 'robot_recorded', 'actions': motion},
            'execution': {'from': 'seen_by_model', 'calls': calls, 'full_results_file': f'public/history/{rounds[index].name}',
                          'calls_note': 'the calls and their arguments are the model\'s; each call says under "from" who received its result '
                                        '(seen_by_model: a direct call; seen_by_program: a call a submitted program made, the model got model_received and '
                                        'the fields under returned_by_program; after_last_model_input: no model input was sent after this round; '
                                        'delivery_not_known: cannot be told) and under "to_model" the evidence'},
            # measured_on_the_spot holds only what the model was given; what only a program received is listed apart
            'effect': {'from': 'seen_by_model', 'measured_on_the_spot': [{'tool': c['tool'], 'level': c['level'], **model_got(c)} for c in calls if model_got(c)],
                       'measured_inside_programs': {'from': SEEN_BY_PROGRAM, 'note': 'received by a program the model submitted; neither its one-line summary '
                                                    'nor the program\'s own returned result carried it, so it was not given to the model',
                                                    'items': [{'tool': c['tool'], **only_program(c)} for c in calls if only_program(c)]},
                       'measured_after_last_model_input': {'from': AFTER_LAST, 'note': 'prepared by the host after the model\'s last input; '
                                                           'the run ended, so it was never sent to the model',
                                                           'items': [{'tool': c['tool'], 'level': c['level'], **prepared(c)} for c in calls
                                                                     if delivered(c) == 'not_sent' and prepared(c)]},
                       'measured_delivery_not_known': {'from': NOT_KNOWN, 'note': 'prepared by the host; whether a later model input carried it is not on record',
                                                       'items': [{'tool': c['tool'], 'level': c['level'], **prepared(c)} for c in calls
                                                                 if delivered(c) == 'not_known' and prepared(c)]},
                       'observation_id': after, 'images': images(packet(after)), 'robot': arm_state(packet(after)),
                       'model_next_round': None if following is None else {'previous_result': following.get('previous_result'), 'saw': following.get('observation'),
                                                                         'judgement': following.get('judgement')},
                       'self_verdict': (following or {}).get('previous_step_check') or None},
            'gaps': gaps,
            'unplaced': {'from': 'robot_recorded',
                         'cost': {'requests': (ledger.get('tokens') or {}).get('requests'), 'input_tokens': (ledger.get('tokens') or {}).get('input_tokens'),
                                  'cached_input_tokens': (ledger.get('tokens') or {}).get('cached_input_tokens'),
                                  'output_tokens': (ledger.get('tokens') or {}).get('output_tokens'), 'shell_commands': len(ledger.get('commands') or [])},
                         'control_steps_this_round': sum(m['control_steps'] or 0 for m in motion)},
            'contains_scene_coordinates': True, 'coordinate_scrub': 'not_applied',
        }
        if not keep_coordinates:
            for c in calls: strip_code(c, f'public/history/{rounds[index].name}')     # program text never goes in, whatever the outcome
            cleaner = Scrub()
            for part in ('situation', 'subtask', 'target_state', 'constraints', 'motion', 'execution', 'effect'): record[part] = cleaner(record[part], part)
            # True only when nothing was left that could not be judged; needs_review -> None (not known), never False
            record['coordinate_scrub'] = cleaner.state()
            record['coordinate_scrub_found'] = {'removed': sorted(set(cleaner.removed)), 'needs_review': cleaner.review}
            record['contains_scene_coordinates'] = None if cleaner.review else False
        records.append(record)
    return records, {'rounds': len(records), 'receipts': len(receipts), 'receipts_not_linked': len(receipts) - len(taken),
                     'receipts_joined_by_action_id': linked['action_id'], 'receipts_joined_by_control_steps': linked['ticks'],
                     'receipts_ending_after_their_call': tick_mismatch,
                     'records_needing_coordinate_review': sum(r['coordinate_scrub'] == 'needs_review' for r in records)}


def say(value, missing='不知道'):
    return missing if value in (None, '', [], {}) else str(value)


def pose(p):
    if isinstance(p, list): return '位置 (%.3f, %.3f, %.3f) 米' % tuple(p[:3])
    return '位置略' if p == OMITTED else '位置不知道'


def mm(value):
    return '不知道' if value is None else str(round(value * 1000, 1))


def markdown(records, summary):
    """The records as a person reads them, in the user's eight parts."""
    s = records[0]['source'] if records else {}
    mode_zh = {'sensor_only': '仅传感器模式', 'coordinates_open': '空间坐标开放模式', 'full_information': '全信息可行性测试'}
    lines = [f'# 经验记录：{s.get("task")} / {s.get("run")}', '',
             f'布局 {s.get("layout")}，机器人 {s.get("robot")}，{mode_zh.get(s.get("mode"), s.get("mode"))}，模型 {s.get("model")}，harness {s.get("harness_version")}；'
             f'本次任务运行的记忆{"开" if s.get("single_run_memory") else "关"}，无具体任务提示模式{"开" if s.get("no_task_hints") else "关"}。',
             f'共 {summary["rounds"]} 轮、{summary["receipts"]} 个机器人动作，其中 {summary["receipts_not_linked"]} 个没能对上是哪一轮。', '',
             '每轮一条。“模型的原话”是它当轮报告里写的英文原文。写“不知道”“空缺”的地方是记录里没有，没有补。',
             '坐标' + ('保留。' if records and records[0]['coordinate_scrub'] == 'not_applied' else '不记（位置、位姿、像素和模型原话里的坐标都略去）；准确数值仍在这次任务运行自己的文件里。'),
             ] + ([f'有 {len(review)} 轮的原话里还有数字紧挨着坐标轴字母或“位置”一类的词，脚本判断不了是不是坐标，没有删，标为待审（needs_review）：第 '
                   + '、'.join(str(r['situation']['round']) for r in review) + ' 轮。'] if (review := [r for r in records if r.get('coordinate_scrub') == 'needs_review']) else []) + ['']
    for r in records:
        sit, sub, tgt, con, eff = r['situation'], r['subtask'], r['target_state'], r['constraints'], r['effect']
        lines += [f'## 第 {sit["round"]} 轮', '', '**一、什么情况下**（模型当时看到的）',
                  f'- 画面：{say(sit["observation_id"])}，仿真时间 {say(sit["simulation_s"])} 秒，还剩 {say(sit["control_steps_left"])} 个控制步']
        for arm, st in sit['robot'].items():
            lines.append(f'- {arm} 臂：{pose(st.get("pose_xyz_xyzw"))}，两指开度合计 {mm(st.get("finger_sum_m"))} 毫米')
        lines += [f'- 模型的原话（看到了什么）：{say(sit["model_saw"])}', f'- 模型的原话（上一步的结果）：{say(sit["model_on_previous_step"])}', '',
                  f'**二、任务**：{say(r["task"]["sentence"])}', '',
                  '**三、细分的任务**', f'- 模型的原话（下一步做什么）：{say(sub["model_next_action"])}',
                  f'- 模型的原话（判断）：{say(sub["model_judgement"])}', f'- 按用到的工具标的种类：{say("、".join(sub["kinds_from_tools"]))}', '',
                  '**四、目标的状态**', f'- 目标物：{tgt["object"] or r["gaps"].get("target_state.object", "不知道")}',
                  f'- 现在的状态：{tgt["now"] or r["gaps"].get("target_state.now", "不知道")}',
                  f'- 想要达到的（模型的原话，验证标准）：{say(tgt["wanted_after"])}', '',
                  '**五、周围的限制**', f'- 模型的原话（不确定的）：{say(con["model_uncertainty"])}', f'- 模型的原话（还需要的信息）：{say(con["model_needs"])}',
                  f'- 还剩 {say(con["control_steps_left"])} 个控制步、{say(con["rounds_left"])} 轮',
                  '- 工具报告的阻碍：' + ('没有' if not con['blocks_reported'] else '；'.join(json.dumps(b, ensure_ascii=False) for b in con['blocks_reported'])),
                  f'- 生效的限制：{r["gaps"]["constraints.limits_in_force"]}', '',
                  '**六、怎么运动**（机器人自己记下的，模型当时没看）']
        if not r['motion']['actions']: lines.append(f'- {r["gaps"].get("motion", "不知道")}')
        for m in r['motion']['actions']:
            parts = []
            for arm, a in m['per_arm'].items():
                where = f'{pose(a["start_pose_xyz_xyzw"])} → {pose(a["end_pose_xyz_xyzw"])}，' if isinstance(a['start_pose_xyz_xyzw'], list) else ''
                parts.append(f'{arm} 臂 {where}移动 {mm(a["moved_m"])} 毫米（向上 {mm(a["up_m"])}、水平 {mm(a["sideways_m"])}），'
                             f'两指开度 {mm(a["finger_sum_start_m"])} → {mm(a["finger_sum_end_m"])} 毫米')
            lines.append(f'- {m["action"]}：{"；".join(parts) or "不涉及手臂"}；{say(m["control_steps"])} 个控制步（{m["simulation_s"]} 秒），走法 {say(m["strategy"], "不适用")}，'
                         f'结果 {say(m["execution_status"])}' + (f'（{m["failure_code"]}）' if m['failure_code'] else '') + f'；逐步读数 `{say(m["per_step_trace"])}`')
        lines += ['', '**七、怎么执行**（模型发出的工具调用，按顺序）']
        if not r['execution']['calls']: lines.append(f'- {r["gaps"].get("execution", "不知道")}')
        for c in r['execution']['calls']:
            where = '程序里' if c['level'] == 'in_program' else '直接调用'
            lines.append(f'- {c["tool"]}（{where}）参数 `{json.dumps(c["arguments"], ensure_ascii=False)[:300]}`'
                         + (f'；程序源码 `{c["program"]["source"]}`' if c.get('program') else '') + f'；对应动作 {len(c.get("receipts") or [])} 个'
                         + {'not_sent': '；结果在模型最后一次输入之后才产生，没有交给模型', 'not_known': '；结果有没有交给模型，记录里看不出来'}.get(delivered(c), ''))
        lines += ['', '**八、这一次执行以后的效果**', '- 当场量到的：' + ('没有' if not eff['measured_on_the_spot'] else '')]
        for m in eff['measured_on_the_spot']:
            lines.append(f'  - {m["tool"]}' + ('（程序里，模型拿到的一行和程序自己交回的结果）' if m.get('level') == 'in_program' else '') + '：' + json.dumps({k: v for k, v in m.items() if k not in ('tool', 'level')}, ensure_ascii=False)[:420])
        for c in r['execution']['calls']:
            if c.get('returned_by_program') and delivered(c) == 'sent':
                lines.append(f'  - 其中 {c["tool"]} 的 ' + '、'.join(f'{k}（见 {v["found_at"]}）' for k, v in c['returned_by_program'].items())
                             + ' 是程序在自己的返回结果里交给模型的')
        for key, title in (('measured_after_last_model_input', '- 在模型最后一次输入之后才产生、没有交给任何模型的读数（任务运行已结束）：'),
                           ('measured_delivery_not_known', '- 有没有交给模型、记录里看不出来的读数：')):
            items = (eff.get(key) or {}).get('items') or []
            if items: lines.append(title)
            for m in items:
                lines.append(f'  - {m["tool"]}' + ('（程序里）' if m.get('level') == 'in_program' else '') + '：' + json.dumps({k: v for k, v in m.items() if k not in ('tool', 'level')}, ensure_ascii=False)[:420])
        inside = (eff.get('measured_inside_programs') or {}).get('items') or []
        if inside: lines.append('- 只有模型写的程序当场拿到、一行摘要和程序自己的返回结果里都没有、没有交给模型的读数：')
        for m in inside:
            lines.append(f'  - {m["tool"]}：' + json.dumps({k: v for k, v in m.items() if k != 'tool'}, ensure_ascii=False)[:420])
        lines.append(f'- 之后的画面：{say(eff["observation_id"])}')
        if eff['model_next_round']:
            lines += [f'- 模型下一轮的原话（上一步的结果）：{say(eff["model_next_round"]["previous_result"])}',
                      f'- 模型下一轮的原话（看到了什么）：{say(eff["model_next_round"]["saw"])}']
        else: lines.append(f'- 模型下一轮怎么说：{r["gaps"].get("effect.model_next_round", "不知道")}')
        lines += [f'- 模型的自评（它自己上一轮定的验证标准达到了没有）：{eff["self_verdict"] or r["gaps"].get("effect.self_verdict", "不知道")}', '',
                  '**没法对应到八项里的**', f'- 这一轮的花费：{json.dumps(r["unplaced"]["cost"], ensure_ascii=False)}；用掉 {r["unplaced"]["control_steps_this_round"]} 个控制步', '']
    return '\n'.join(lines) + '\n'


def write(run, out, keep_coordinates=False):
    """Build the records of one task run and write them to ``out``; returns the counts."""
    records, summary = build(run, keep_coordinates)
    write_file(Path(out) / 'records.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    write_file(Path(out) / 'records.zh.md', markdown(records, summary))
    return dict(summary, coordinates_kept=bool(keep_coordinates), schema=SCHEMA)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build'); b.add_argument('--run', action='append', required=True); b.add_argument('--out', required=True)
    b.add_argument('--keep-coordinates', action='store_true', help='keep poses, positions and pixel lists (default: left out)')
    b.add_argument('--outside-container', action='store_true', help='tests only')
    args = parser.parse_args(argv)
    root = Path(args.out) if args.outside_container else container_path(args.out)
    for run in args.run:
        task = (read(run, 'config.json') or {}).get('task', 'unknown')
        out = root / str(task) / Path(run).name
        print(out, json.dumps(write(run, out, args.keep_coordinates), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())

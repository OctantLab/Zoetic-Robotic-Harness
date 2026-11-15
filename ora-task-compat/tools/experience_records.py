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
  robot_recorded   the robot / host recorded it; the model did not look at it (receipts, per-step traces, timing)

Files read (allow-list; nothing else is opened, and no path with a ``private`` component):
  config.json, task-instruction.json, public/history/round-*.json, public/observations/<id>/packet.json,
  receipts/action-*.json, program-runs/<id>/record.json, ledger/round-*.json (token and request counts only).
``trial-report.json`` is not read: it carries the offline evaluation.

Coordinates are left out (user, 2026-11-15: the experience is to guide how another model thinks about and solves a
step, not to carry positions): poses, positions and pixel lists become a mark, coordinate tuples in the model's own
sentences too. What stays is relative and scalar: how far and how much upward an arm moved, finger opening, steps,
outcomes. ``--keep-coordinates`` keeps everything; the exact values are always still in the run's own files, which every
record points to.

With ``--self-check-report`` on in a task run, the model's report names the target, its state and whether its own
criterion of the round before was met; the records then carry those instead of gaps.

After a task run the worker writes ``<run>/experience-records/`` by itself (launcher switch ``--no-experience-records``).

Usage:
  experience_records.py build --run <run dir> [--run ...] --out <dir> [--keep-coordinates]
        writes <out>/<task>/<run>/records.jsonl and records.zh.md (the output folder must be in the Test container)
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experience_extract import container_path, public_file, write as write_file

SCHEMA = 'zoetic.experience.record.v1'
TICK_S = 0.04
ALLOWED = ('config.json', 'task-instruction.json', 'public/history/', 'public/observations/', 'receipts/', 'program-runs/', 'ledger/')
KIND = {'grasp_and_verify': '夹取', 'surface_pinch': '夹取', 'carry_to': '搬运', 'place_and_release': '放下', 'observe': '观察',
        'move_pose': '移动', 'move_to': '移动', 'rotate_wrist': '转手腕', 'rotate_pitch': '转手腕', 'set_gripper': '开合夹爪',
        'recover_pose': '回到之前或原位', 'wait_ticks': '等待', 'end_turn': '结束回合', 'finish_episode': '声明结束',
        'mark_point': '量图', 'geometry_query': '量图', 'align_plan': '量图', 'compute': '计算', 'scene_truth': '查空间坐标',
        'vision_ground': '找物体', 'vision_segment': '找物体', 'grasp_plan': '抓取规划', 'grasp_execute': '夹取', 'reach_map': '查够得着范围'}
BRIEF = ('execution_status', 'failure_code', 'failure_stage', 'reached', 'grip_state', 'lift_requested_m', 'lift_achieved_m', 'finger_sum_m',
         'holding_estimate', 'gripper_opened', 'released', 'retreated', 'remaining_m', 'error_xyz_m', 'within_tolerance', 'tolerance_m',
         'termination', 'tool_calls_made', 'skipped', 'reason', 'note', 'advice', 'claim_boundary', 'error', 'no_op', 'status')
MODE = (('scene_truth_todos', 'full_information'), ('privileged_scene_info', 'coordinates_open'))
OMITTED = '（坐标略）'
TUPLES = re.compile(r'[\[(]\s*-?\d+(?:\.\d+)?\s*(?:,\s*-?\d+(?:\.\d+)?\s*)+[\])](?:\s*m\b)?|\b[xyz]\s*[=≈:]\s*-?\d+(?:\.\d+)?(?:\s*m\b)?')


def scrub(value):
    """Leave out coordinates: lists of numbers (positions, poses, pixels) and coordinate tuples inside sentences. Single numbers stay."""
    if isinstance(value, str): return TUPLES.sub(OMITTED, value)
    if isinstance(value, list):
        if len(value) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value): return OMITTED
        return [scrub(v) for v in value]
    if isinstance(value, dict): return {k: scrub(v) for k, v in value.items()}
    return value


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


def calls_of(run, tool_results):
    """Tool calls of a round in execution order; a program is followed by the calls it made."""
    out = []
    for index, call in enumerate(tool_results or []):
        result = call.get('result') if isinstance(call.get('result'), dict) else {}
        entry = {'tool': call.get('name'), 'level': 'top', 'arguments': call.get('arguments'), 'result_brief': brief(result),
                 'observation_after': observation_of(result), 'full_result': f'tool_results[{index}]'}
        inner = []
        if call.get('name') == 'run_program' and result.get('program_id'):
            entry['program'] = {'id': result['program_id'], 'source': f'program-runs/{result["program_id"]}/source.py'}
            record = read(run, f'program-runs/{result["program_id"]}/record.json') or {}
            for k, c in enumerate(record.get('calls') or []):
                r = c.get('result') if isinstance(c.get('result'), dict) else {}
                inner.append({'tool': c.get('name'), 'level': 'in_program', 'arguments': c.get('arguments'), 'result_brief': brief(r),
                              'observation_after': observation_of(r), 'full_result': f'program-runs/{result["program_id"]}/record.json calls[{k}]'})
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
    records, cursor, last_observation = [], 0, initial
    for index, item in enumerate(history):
        report = item.get('report') or {}; calls = calls_of(run, item.get('tool_results'))
        ledger = read(run, f'ledger/round-{index:04d}.json') or {}
        fields = (ledger.get('host_input') or {}).get('prompt_fields') or {}
        before = fields.get('observation_id') or last_observation
        status = fields.get('run_status') or {}
        motion = []
        for c in calls:
            end = ticks_used(c['observation_after'], allowed) if allowed else None
            mine = []
            while end is not None and cursor < len(receipts) and (receipts[cursor].get('sim_steps_total') or 0) / 10 <= end + 1e-6:
                mine.append(movement(receipts[cursor])); cursor += 1
            c['receipts'] = [m['receipt'] for m in mine]; motion += mine
            if c['observation_after']: last_observation = c['observation_after']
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
        if calls and not motion: gaps['motion'] = '这一轮没有机器人动作（只拍照、量图或计算），或动作对不上回执'
        if following is None: gaps['effect.model_next_round'] = '不知道：这是最后一轮，模型没有再说上一步的结果'
        kinds = []
        for c in calls:
            k = KIND.get(c['tool'], c['tool'])
            if c['tool'] != 'run_program' and k not in kinds: kinds.append(k)
        record = {
            'schema': SCHEMA, 'record_id': f'{source["task"]}/{run.name}/round-{index:04d}', 'source': source,
            'situation': {'from': 'seen_by_model', 'round': index, 'observation_id': before,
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
                            'blocks_reported': [{'tool': c['tool'], **{k: c['result_brief'][k] for k in ('failure_code', 'reason', 'advice', 'note', 'error') if k in c['result_brief']}}
                                                for c in calls if any(k in c['result_brief'] for k in ('failure_code', 'reason', 'error'))],
                            'limits_in_force': None},
            'motion': {'from': 'robot_recorded', 'actions': motion},
            'execution': {'from': 'seen_by_model', 'calls': calls, 'full_results_file': f'public/history/{rounds[index].name}'},
            'effect': {'from': 'seen_by_model', 'measured_on_the_spot': [{'tool': c['tool'], **c['result_brief']} for c in calls if c['result_brief']],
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
            'contains_scene_coordinates': True,
        }
        if not keep_coordinates:
            for c in calls:      # a program's text is full of positions; the record points to the file instead
                if c.get('program') and isinstance(c.get('arguments'), dict) and 'source' in c['arguments']:
                    c['arguments'] = dict(c['arguments'], source=f'（程序源码见 {c["program"]["source"]}）')
            for part in ('situation', 'subtask', 'target_state', 'constraints', 'motion', 'execution', 'effect'): record[part] = scrub(record[part])
            record['contains_scene_coordinates'] = False
        records.append(record)
    leftover = len(receipts) - cursor
    return records, {'rounds': len(records), 'receipts': len(receipts), 'receipts_not_linked': leftover}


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
             '坐标' + ('保留。' if records and records[0]['contains_scene_coordinates'] else '不记（位置、位姿、像素和模型原话里的坐标都略去）；准确数值仍在这次任务运行自己的文件里。'), '']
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
                         + (f'；程序源码 `{c["program"]["source"]}`' if c.get('program') else '') + f'；对应动作 {len(c.get("receipts") or [])} 个')
        lines += ['', '**八、这一次执行以后的效果**', '- 当场量到的：' + ('没有' if not eff['measured_on_the_spot'] else '')]
        for m in eff['measured_on_the_spot']:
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

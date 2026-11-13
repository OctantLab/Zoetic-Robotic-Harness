"""Replay one finished task run into a shared information board (read-only prototype; no simulator, no model calls).

Usage: replay.py <run directory> --out <directory> [--snapshots all|none]

Reads only what the model of that run could read, plus the run's own non-private bookkeeping:
  config.json (a fixed list of keys), public/history/round-*.json, public/observations/*/packet.json,
  receipts/action-*.json, ledger/round-*.json when present (call times and tokens only).
It never opens a file or directory whose name starts with 'private-'.

Writes:  events.jsonl            the append-only log (schema.ENTRY_SCHEMA)
         snapshots/round-NNNN.json   what every role could read when round N was decided (schema.STATE_SCHEMA)
         snapshots/final.json
         replay-summary.json     counts, how receipts were matched to rounds, and how old each action's information was

In the recorded runs there is one model. It is replayed as the role 'executor' holding the execution seat of every
arm. Occupancy claims did not exist in those runs: they are derived here from the measured motion of each action and
marked `derived_in_replay`.
"""
import bisect
import hashlib
import json
import re
import sys
from pathlib import Path

try: from . import schema, board as boards, geometry
except ImportError: import schema, board as boards, geometry

CONFIG_KEYS = ('task', 'layout_id', 'robot', 'toolset', 'policy_model', 'harness_release', 'privileged_scene_info',
               'scene_truth_todos', 'single_run_memory_hindsight', 'todos_run_memory_hindsight', 'depth_camera',
               'model_backends')
ACTION_ID = re.compile(r'action-[0-9a-f]{32}')
OBSERVATION_ID = re.compile(r'obs-[0-9a-f]{16}')
CLAIM_RADIUS_M = 0.08          # placeholder half-width of the gripper's swept volume; not calibrated
EMPTY_ANSWERS = {'', 'none', 'none.', 'n/a', 'nothing', 'nothing.', 'no', 'no.'}


def public(path):
    """Refuse host-private records by name."""
    path = Path(path)
    if any(part.startswith('private-') for part in path.parts): raise PermissionError(f'host-private path refused: {path}')
    return path


def load(path, default=None):
    try: return json.loads(public(path).read_text())
    except (OSError, ValueError): return default


def information_mode(config):
    if config.get('scene_truth_todos'): return 'sim_direct_read_plus_source'
    return 'sim_direct_read' if config.get('privileged_scene_info') else 'sensor_only'


def position(state): return [round(value, 4) for value in state['pose_xyz_xyzw'][:3]]


class Run:
    """The public records of one task run, indexed."""

    def __init__(self, folder):
        self.folder = folder = Path(folder)
        config = load(folder / 'config.json', {}) or {}
        self.config = {key: config.get(key) for key in CONFIG_KEYS}
        self.rounds = [load(path) for path in sorted(public(folder / 'public' / 'history').glob('round-*.json'))]
        self.rounds = [item for item in self.rounds if isinstance(item, dict)]
        self.receipts = [item for item in (load(path) for path in sorted(public(folder / 'receipts').glob('action-*.json'))) if item]
        self.receipt_index = {item.get('action_id'): index for index, item in enumerate(self.receipts)}
        self.finished = [item.get('finished_unix_s') or float('inf') for item in self.receipts]
        self.packets = {}
        for path in public(folder / 'public' / 'observations').glob('obs-*/packet.json'):
            packet = load(path)
            if packet: self.packets[packet['observation_id']] = packet
        self.ledger = {}
        for path in public(folder / 'ledger').glob('round-*.json'):
            item = load(path)
            if item: self.ledger[item['round']] = item

    def anchor(self, text):
        """Index of the latest receipt a piece of text proves has finished: an action it names, or an observation it
        names that was captured after that action finished (receipts are in execution order)."""
        found = [self.receipt_index[i] for i in ACTION_ID.findall(text) if i in self.receipt_index]
        found += [self.packet_anchor(self.packets[obs]) for obs in OBSERVATION_ID.findall(text) if obs in self.packets]
        return max(found, default=-1)

    def packet_anchor(self, packet):
        """Last receipt finished before this packet was captured (by the packet's own action id, else by wall time)."""
        named = self.receipt_index.get(((packet.get('action_result') or {}).get('action_id')), -1)
        captured = packet.get('captured_unix_s')
        if captured is None: return named
        return max(named, bisect.bisect_right(self.finished, captured) - 1)


def start_hint(run, index):
    """The observation a round was decided on, when the records say so directly: the ledger, else the report's own citation."""
    if index >= len(run.rounds): return None, 'unknown'
    obs = ((run.ledger.get(index) or {}).get('host_input') or {}).get('prompt_fields', {}).get('observation_id')
    if obs in run.packets: return obs, 'ledger'
    record = run.rounds[index]
    produced = set(OBSERVATION_ID.findall(json.dumps(record.get('tool_results'), ensure_ascii=False)))
    cited = [i for i in OBSERVATION_ID.findall(json.dumps(record.get('report'), ensure_ascii=False)) if i in run.packets and i not in produced]
    return (cited[0], 'cited_in_report') if cited else (None, 'unknown')


def assign_receipts(run):
    """For every tool call of every round, the receipts it produced. Receipts are in execution order, so a call's
    result that names an action (or an observation taken after an action) fixes everything up to that action; the
    observation the next round was decided on closes the round."""
    cursor, plan, how = 0, [], {'by_call_result': 0, 'by_round_boundary': 0, 'of_which_possibly_from_the_previous_call': 0, 'unplaced': 0}
    for index, record in enumerate(run.rounds):
        calls, results = [], record.get('tool_results') or []
        for call in results:
            text = json.dumps(call.get('result'), ensure_ascii=False)
            anchor = run.anchor(text) if call.get('name') not in schema.READ_ONLY_TOOLS else -1
            taken = list(range(cursor, anchor + 1)) if anchor >= cursor else []
            if calls and taken and not calls[-1] and results[len(calls) - 1].get('name') in schema.MUTATING_TOOLS and len(taken) > 1:
                how['of_which_possibly_from_the_previous_call'] += len(taken) - 1
            how['by_call_result'] += len(taken)
            cursor = max(cursor, anchor + 1)
            calls.append(taken)
        obs, _ = start_hint(run, index + 1)
        boundary = run.packet_anchor(run.packets[obs]) if obs else -1
        if boundary >= cursor and calls:
            changing = [i for i, call in enumerate(results) if call.get('name') not in schema.READ_ONLY_TOOLS]
            empty = [i for i in changing if not calls[i]]
            target = (empty or changing or [len(calls) - 1])[-1]
            calls[target] = sorted(calls[target] + list(range(cursor, boundary + 1)))
            how['by_round_boundary'] += boundary + 1 - cursor; cursor = boundary + 1
        plan.append(calls)
    how['unplaced'] = len(run.receipts) - cursor
    return plan, how


def round_observation(run, index, first_receipt, mentioned_first):
    """The observation the model was handed at the start of a round, and how we know."""
    obs, source = start_hint(run, index)
    if obs: return obs, source
    usable = [packet for packet in run.packets.values() if run.packet_anchor(packet) < first_receipt
              and mentioned_first.get(packet['observation_id'], -1) < index]
    if usable: return max(usable, key=lambda packet: packet.get('sequence', -1))['observation_id'], 'latest_before_round'
    return None, 'unknown'


def tool_arm(call, receipts):
    arguments = call.get('arguments') if isinstance(call.get('arguments'), dict) else {}
    if arguments.get('arm') in ('left', 'right'): return [arguments['arm']]
    if isinstance(arguments.get('targets'), dict): return sorted(arguments['targets'])
    return sorted({arm for receipt in receipts for arm in receipt.get('target_arms') or []})


def arm_path(receipts, arm):
    """Measured end-effector positions of one arm through a list of receipts (start, then after each action that targeted it)."""
    path = []
    for receipt in receipts:
        if arm not in (receipt.get('target_arms') or []): continue
        before, after = (receipt.get('before') or {}).get(arm), (receipt.get('after') or {}).get(arm)
        if not (before and after): continue
        if not path: path.append(position(before))
        path.append(position(after))
    return path


def receipt_body(receipt):
    arms = [arm for arm in ('left', 'right') if arm in (receipt.get('after') or {})]
    return {'action_id': receipt.get('action_id'), 'action': receipt.get('action'), 'target_arms': receipt.get('target_arms') or [],
            'execution_status': receipt.get('execution_status'), 'failure_stage': receipt.get('failure_stage'),
            'failure_code': receipt.get('failure_code'), 'physics_steps': receipt.get('physics_steps'),
            'world_mutation_sequence': receipt.get('world_mutation_sequence'),
            'end_effector_before_m': {arm: position(receipt['before'][arm]) for arm in arms if arm in (receipt.get('before') or {})},
            'end_effector_after_m': {arm: position(receipt['after'][arm]) for arm in arms},
            'gripper_after': {arm: round(receipt['after'][arm].get('gripper', float('nan')), 4) for arm in arms},
            'frame': next((receipt['after'][arm].get('pose_frame') for arm in arms), None)}


def replay(folder, out=None, snapshots='all'):
    run = Run(folder); board = boards.Board(); config = run.config
    model, robot = config.get('policy_model'), config.get('robot')
    plan, how = assign_receipts(run)
    mentioned_first = {}
    for index, record in enumerate(run.rounds):
        for obs in OBSERVATION_ID.findall(json.dumps(record.get('tool_results'), ensure_ascii=False)): mentioned_first.setdefault(obs, index)
    posted, states, per_round, ages, call_ages, failed = set(), [], [], [], [], []
    mutation, clock = 0, {'sim_s': None, 'wall_unix_s': None}

    def written(index): return {'round': index, 'world_mutation': mutation, **clock}

    def post_observation(obs, index):
        packet = run.packets.get(obs)
        if obs in posted or packet is None: return
        posted.add(obs)
        clock.update(sim_s=packet.get('simulation_seconds'), wall_unix_s=packet.get('captured_unix_s'))
        ref = f'public/observations/{obs}/packet.json'
        board.append(schema.entry('observation', 'host.observation', written(index), {
            'observation_id': obs, 'sequence': packet.get('sequence'), 'cameras': sorted(packet.get('cameras') or {}),
            'simulation_seconds': packet.get('simulation_seconds'), 'after_action': (packet.get('action_result') or {}).get('action_id'),
            'missing_sensors': packet.get('missing_sensors')}, observations=[obs], confidence='measured', until='never', robot=robot, ref=ref))
        for arm, state in ((packet.get('proprioception') or {}).get('end_effectors') or {}).items():
            board.append(schema.entry('robot_state', 'host.observation', written(index), {
                'end_effector_m': position(state), 'frame': state.get('pose_frame'), 'gripper_opening': round(state.get('gripper', float('nan')), 4),
                'gripper_command': state.get('gripper_command_target'), 'arm_joint_qpos': [round(q, 4) for q in state.get('arm_joint_qpos') or []]},
                observations=[obs], confidence='measured', until='world_mutation', until_value=mutation + 1, robot=robot, arm=arm, ref=ref))

    arms = sorted({arm for packet in run.packets.values() for arm in ((packet.get('proprioception') or {}).get('end_effectors') or {})}) or ['left', 'right']
    board.append(schema.entry('control', 'host.arbiter', {'round': 0, 'world_mutation': 0, **clock},
                              {'event': 'grant', 'arms': arms, 'to_role': 'executor', 'to_instance': 'policy',
                               'note': 'recorded runs have one model; it holds every seat'}, until='never', robot=robot))
    for index, record in enumerate(run.rounds):
        first_receipt = min((i for call in plan[index] for i in call), default=mutation)
        obs, obs_source = round_observation(run, index, first_receipt, mentioned_first)
        if obs: post_observation(obs, index)
        ledger = run.ledger.get(index) or {}
        if snapshots == 'all': states.append((index, board.state(index)))
        report = record.get('report') if isinstance(record.get('report'), dict) else {}
        cited = [i for i in dict.fromkeys(OBSERVATION_ID.findall(json.dumps(report, ensure_ascii=False))) if i in run.packets]
        basis = list(dict.fromkeys(([obs] if obs else []) + cited))
        who = dict(model=model, instance='policy')
        history_ref = f'public/history/round-{record.get("round", index):04d}.json'
        intent = board.append(schema.entry('intent', 'executor', written(index), {
            key: report.get(key) for key in ('observation', 'judgement', 'uncertainty', 'next_action', 'verification', 'previous_result')},
            observations=basis, entries=[] if basis else ['bb-000000'], confidence='claimed', until='world_mutation', until_value=mutation + 1,
            robot=robot, ref=history_ref, **who))
        need = str(report.get('needed_information') or '').strip()
        if need.lower() not in EMPTY_ANSWERS:
            board.append(schema.entry('question', 'executor', written(index), {'text': need}, entries=[intent], confidence='claimed', robot=robot, ref=history_ref, **who))
        round_start, executed, failures, mutating = mutation, 0, 0, 0
        for position_in_round, (call, taken) in enumerate(zip(record.get('tool_results') or [], plan[index])):
            name, receipts = call.get('name'), [run.receipts[i] for i in taken]
            kind = 'mutates_world' if name in schema.MUTATING_TOOLS else 'read_only' if name in schema.READ_ONLY_TOOLS else 'unknown'
            mutating += kind == 'mutates_world'
            call_arms = tool_arm(call, receipts)
            if receipts: call_ages.append(mutation - round_start)
            arguments = json.dumps(call.get('arguments'), ensure_ascii=False, sort_keys=True)
            proposal = board.append(schema.entry('proposal', 'executor', written(index), {
                'tool': name, 'arguments': call.get('arguments') if len(arguments) <= 600 else {'chars': len(arguments), 'sha256': hashlib.sha256(arguments.encode()).hexdigest()},
                'effect': kind, 'arms': call_arms, 'position_in_round': position_in_round},
                observations=basis, entries=[intent], confidence='claimed', until='world_mutation', until_value=mutation + 1,
                robot=robot, arm=call_arms[0] if len(call_arms) == 1 else None, ref=f'{history_ref}#/tool_results/{position_in_round}', **who))
            for arm in call_arms:
                path = arm_path(receipts, arm)
                if not receipts or len(path) < 2: continue
                board.append(schema.entry('claim', 'executor', written(index), {
                    'resource': f'arm:{arm}', 'mode': 'exclusive', 'derived_in_replay': True,
                    'region': {'frame': receipts[0]['before'][arm].get('pose_frame'), 'path': path, 'radius_m': CLAIM_RADIUS_M,
                               'note': 'measured gripper path of this call, widened by a placeholder radius; the arm links are not included'}},
                    entries=[proposal], confidence='estimated', until='action', until_value=receipts[-1].get('action_id'), robot=robot, arm=arm, **who))
            for receipt_index, receipt in zip(taken, receipts):
                ages.append(mutation - round_start); mutation = receipt_index + 1; executed += 1
                clock.update(wall_unix_s=receipt.get('finished_unix_s'))
                body = receipt_body(receipt)
                entry_id = board.append(schema.entry('action_receipt', 'host.execution', written(index), body, actions=[receipt.get('action_id')],
                                                     entries=[proposal], confidence='measured', until='never', robot=robot,
                                                     ref=f'receipts/action-{receipt_index:04d}.json'))
                if receipt.get('execution_status') != 'reached':
                    failures += 1
                    failed.append({'round': index, 'action_id': receipt.get('action_id'), 'failure_code': receipt.get('failure_code'), 'tool': name,
                                   'proposal': proposal, 'receipt': entry_id, 'decision_snapshot': f'snapshots/round-{index:04d}.json',
                                   'information_age_world_changes': ages[-1]})
            if not receipts:
                text = json.dumps(call.get('result'), ensure_ascii=False, sort_keys=True)
                board.append(schema.entry('tool_result', 'host.tools', written(index), {
                    'tool': name, 'result_chars': len(text), 'result_sha256': hashlib.sha256(text.encode()).hexdigest(),
                    'error': (call.get('result') or {}).get('error') if isinstance(call.get('result'), dict) else None},
                    entries=[proposal], confidence='measured', until='never', robot=robot, ref=f'{history_ref}#/tool_results/{position_in_round}'))
            for produced in dict.fromkeys(OBSERVATION_ID.findall(json.dumps(call.get('result'), ensure_ascii=False))): post_observation(produced, index)
        per_round.append({'round': index, 'observation': obs, 'observation_known_by': obs_source, 'tool_calls': len(record.get('tool_results') or []),
                          'world_changing_calls': mutating, 'actions_executed': executed, 'actions_not_reached': failures,
                          'model_call': {'elapsed_seconds': (ledger.get('call') or {}).get('elapsed_seconds', 'unknown'),
                                         'requests': (ledger.get('tokens') or {}).get('requests', 'unknown'),
                                         'tokens': {key: (ledger.get('tokens') or {}).get(key, 'unknown') for key in ('input_tokens', 'cached_input_tokens', 'output_tokens')}}})
    final = board.state(len(run.rounds))
    def histogram(values):
        counts = {}
        for value in values: counts[str(value)] = counts.get(str(value), 0) + 1
        return counts
    summary = {'schema': 'zoetic.blackboard.replay-summary.v0', 'run': Path(folder).name, 'config': config, 'information_mode': information_mode(config),
               'rounds': len(run.rounds), 'receipts': len(run.receipts), 'observations': len(run.packets), 'entries': len(board.log),
               'entries_by_kind': final['entries_by_kind'],
               'entries_by_role': {role: sum(1 for item in board.log if item['author']['role'] == role) for role in schema.ROLES},
               'receipts_matched_to_rounds': how, 'ledger_rounds_available': len(run.ledger),
               'information_age': {'unit': 'world changes since the observation the round was decided on',
                                   'at_tool_call_start': histogram(call_ages), 'at_action_start': histogram(ages),
                                   'note': 'actions inside a composite tool or a submitted program are checked by that tool or program, not by the model'},
               'actions_not_reached': failed, 'per_round': per_round,
               'limits': ['claims are derived from measured motion after the fact; the recorded model never wrote one',
                          'claim regions cover the gripper path only, radius is a placeholder',
                          'a receipt with no action id or later observation in its tool result is attached to the next call that has one']}
    if out:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        board.write(out / 'events.jsonl')
        dump = lambda path, data: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(data, ensure_ascii=False, indent=1)))
        for index, state in states: dump(out / 'snapshots' / f'round-{index:04d}.json', state)
        dump(out / 'snapshots' / 'final.json', final); dump(out / 'replay-summary.json', summary)
    return board, summary


def main(argv):
    if len(argv) < 2: print(__doc__); return 2
    out = argv[argv.index('--out') + 1] if '--out' in argv else None
    snapshots = argv[argv.index('--snapshots') + 1] if '--snapshots' in argv else 'all'
    _, summary = replay(argv[1], out, snapshots)
    print(json.dumps({key: summary[key] for key in ('run', 'information_mode', 'rounds', 'receipts', 'entries', 'entries_by_kind',
                                                    'receipts_matched_to_rounds', 'information_age')}, ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__': sys.exit(main(sys.argv))

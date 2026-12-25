"""Run-local ledger and state card for a small local VLM policy.

Each model call is stateless and short, so the harness carries the bookkeeping the strong CLI agent
did in its own context: what the policy has located, what each arm holds, what was tried and how it
ended, the policy's notes, and how much of the budget is left. Everything on the card comes from this
run only: the public observation packet, the robot's own state, the measured results of the policy's
own calls, and the policy's own notes. Nothing private and nothing from another run is ever added.
"""
import json
import time

HOME_TOLERANCE_RAD = 0.05
LOG_LINES = 8
NOTE_CHARS = 600


class Ledger:
    def __init__(self, run, task, rounds=40, seconds=3600, no_home=False):
        self.run = run; self.task = task; self.rounds = rounds; self.seconds = seconds; self.no_home = no_home
        self.objects = {}; self.holding = {'left': None, 'right': None}
        self.log = []; self.steps = []; self.notes = ''
        self.failed = {}; self.world_gen = 0; self.round = 0
        self.views = []; self.overlay = None; self.pending = None; self.pending_shown = False
        self.finish_bounced = False; self.idle_rounds = 0; self.moved_this_round = False
        self.home_joints = None; self.pick_fails = {}
        (run/'local-policy').mkdir(parents=True, exist_ok=True)

    # -- bookkeeping ---------------------------------------------------------------
    @staticmethod
    def key(name, args):
        return json.dumps([name, args], sort_keys=True)

    def begin_round(self, index, packet):
        if index and not self.moved_this_round: self.idle_rounds += 1
        elif index: self.idle_rounds = 0
        self.round = index; self.steps = []; self.views = []; self.overlay = None; self.moved_this_round = False
        # A verification reminder is shown for the one round after the action that raised it.
        if self.pending and self.pending_shown: self.pending = None; self.pending_shown = False
        elif self.pending: self.pending_shown = True
        if self.home_joints is None:
            self.home_joints = {arm: list(state['arm_joint_qpos']) for arm, state in packet['proprioception']['end_effectors'].items()}

    def remember(self, name, kind, data, description=None, camera='head', observation_id=None):
        self.objects[name] = {'kind': kind, 'description': description, 'camera': camera, 'observation_id': observation_id,
                              'round': self.round, 'gen': self.world_gen, 'target_ref': data.get('target_ref'),
                              **{k: data[k] for k in ('center', 'size', 'top_z', 'support_z', 'height')}}

    def moved(self, name, where):
        """The policy released this object: its remembered position is no longer where it is."""
        obj = self.objects.get(name)
        if not obj: return
        obj['gen'] = -1
        if where: obj['released_near'] = [round(float(x), 3) for x in where]

    def add_note(self, text):
        self.notes = (self.notes + ' | ' + text if self.notes else text)[-NOTE_CHARS:]
        (self.run/'local-policy/notes.txt').write_text(self.notes + '\n')

    def record(self, name, args, out):
        advanced = bool(out.get('physics_advanced'))
        entry = {'round': self.round, 'skill': name, 'args': args, 'result': out}
        with (self.run/'local-policy/skill-log.jsonl').open('a') as f:
            f.write(json.dumps({**entry, 'at': time.time()}, ensure_ascii=False) + '\n')
        if advanced:
            self.world_gen += 1; self.moved_this_round = True
        elif not out.get('ok', True):
            self.failed[self.key(name, args)] = {'gen': self.world_gen, 'round': self.round,
                                                 'why': str(out.get('error') or out.get('failure') or 'failed')[:80]}
        if name == 'pick':
            target = args.get('name'); self.pick_fails[target] = 0 if out.get('ok') else self.pick_fails.get(target, 0) + 1
        if name in ('look', 'find', 'point', 'note'): self.steps.append(entry)
        else: self.log.append(entry)

    def reject(self, reason):
        self.steps.append({'round': self.round, 'skill': None, 'args': None, 'result': {'ok': False, 'error': reason}})

    def private_error(self, name, args, exc):
        with (self.run/'local-policy/private-skill-errors.jsonl').open('a') as f:
            f.write(json.dumps({'round': self.round, 'skill': name, 'args': args, 'error': repr(exc), 'at': time.time()}) + '\n')

    # -- robot's own state -------------------------------------------------------------
    def at_home(self, tools):
        state = tools.session.backend.proprioception()['end_effectors']
        return {arm: max(abs(a - b) for a, b in zip(state[arm]['arm_joint_qpos'], home)) <= HOME_TOLERANCE_RAD
                for arm, home in (self.home_joints or {}).items()}

    def unfinished_business(self, tools):
        """What the episode-end convention still asks for, judged from the robot's own state only."""
        items = [f'the {arm} gripper still holds {name}' for arm, name in self.holding.items() if name]
        state = tools.session.backend.proprioception()['end_effectors']
        items += [f'the {arm} gripper is closed' for arm in state
                  if state[arm].get('gripper_command_target') == 'close' and not self.holding.get(arm)]
        if not self.no_home:
            items += [f'the {arm} arm is not at its start pose' for arm, home in self.at_home(tools).items() if not home]
        return items

    # -- the card ---------------------------------------------------------------------
    def card(self, tools, skills, elapsed_s, step, max_steps):
        lines = [f'TASK: {self.task}',
                 f'ROUND {self.round + 1} of {self.rounds} | time used {int(elapsed_s)} of {self.seconds} s | step {step + 1} of {max_steps} in this round']
        home = self.at_home(tools); state = tools.session.backend.proprioception()['end_effectors']
        lines.append('ARMS:')
        for arm in ('left', 'right'):
            if arm not in state: continue
            tip = [round(float(x), 3) for x in skills.fingertip(arm)[0]]
            fingers = state[arm].get('gripper_finger_qpos') or []
            gap = round(1000*sum(abs(float(x)) for x in fingers), 1)
            grip = f'holding {self.holding[arm]} (not yet proven)' if self.holding.get(arm) else (state[arm].get('gripper_command_target') or 'unknown')
            lines.append(f'- {arm}: fingertip {tip}, gripper {grip}, finger gap {gap} mm, {"at start pose" if home.get(arm) else "away from start pose"}')
        lines.append('REMEMBERED (your estimates from camera depth, not ground truth):')
        if not self.objects: lines.append('- nothing yet')
        for name, o in self.objects.items():
            age = 'released by you; position unknown until you find it again' if o['gen'] == -1 else \
                  'current' if o['gen'] == self.world_gen else f'seen in round {o["round"] + 1}, the robot has moved since'
            if o['kind'] == 'point': lines.append(f'- {name}: spot at {o["center"]} ({age})')
            else: lines.append(f'- {name}: "{o["description"]}" centre {o["center"]}, size {o["size"]}, top z {o["top_z"]}, rests on z {o["support_z"]} ({age})')
        lines.append('RECENT ACTIONS:')
        if not self.log: lines.append('- none yet')
        for e in self.log[-LOG_LINES:]:
            lines.append(f'- round {e["round"] + 1}: {e["skill"]} {json.dumps(e["args"], ensure_ascii=False)} -> {brief(e["result"])}')
        if self.steps:
            lines.append('THIS ROUND SO FAR:')
            for e in self.steps:
                what = 'your reply was rejected' if e['skill'] is None else f'{e["skill"]} {json.dumps(e["args"], ensure_ascii=False)}'
                lines.append(f'- {what} -> {brief(e["result"], 420)}')
        warnings = []
        if self.pending: warnings.append(self.pending)
        for name, count in self.pick_fails.items():
            if count >= 2: warnings.append(f'pick {name} has failed {count} times in a row; small changes rarely help. '
                                           'Try the other arm or another object, or note the limit and move on')
        if self.idle_rounds >= 2: warnings.append(f'the robot has not moved for {self.idle_rounds} rounds; act or finish')
        left = self.rounds - self.round
        if left <= 4: warnings.append(f'only {left} round(s) left, including this one')
        if self.seconds - elapsed_s < 300: warnings.append('less than 5 minutes left')
        if step >= max_steps - 2: warnings.append('last steps of this round: choose a robot action now')
        if warnings: lines += ['ATTENTION:'] + ['- ' + w for w in warnings]
        if self.notes: lines.append('YOUR NOTES: ' + self.notes)
        return '\n'.join(lines)


def brief(result, limit=260):
    text = json.dumps({k: v for k, v in result.items() if k not in ('physics_advanced', 'note')}, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit - 3] + '...'

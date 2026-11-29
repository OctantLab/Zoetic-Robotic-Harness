"""Policy loop for a small local VLM: one short stateless call per step, several steps per round.

Contract with the v0.3 run loop (formal_worker): `policy_call` has the signature and return shape of
`formal_cli.policy_call`. One round = up to `max_steps` model steps. Read-only steps (look / find /
point / note) are executed here and do not advance physics; the round ends when the model chooses a
skill that moves the robot (or finish), which is handed back to the run loop as the round's tool call.
This mirrors what the CLI policies do inside one call with their native tools.

Each step is saved as a training-ready sample (exact input, raw reply, verdict) in
`<run>/local-policy/samples.jsonl` for later correction by a teacher (DAgger).
"""
import hashlib
import json
import threading
import time
from pathlib import Path

from lp_client import LocalChat
from lp_ledger import Ledger
from lp_skills import SKILLS, READ_ONLY, SkillSet

HERE = Path(__file__).resolve().parent
FIELDS = ('last', 'seen', 'think', 'unsure', 'need', 'check')
PIXELS = {'norm1000': 'Image points: u runs left to right and v top to bottom, each from 0 to 1000 across the image.',
          'pixels': 'Image points: u and v are pixels of the 640x480 image, u from the left edge and v from the top.'}


def step_schema(names, strict=True):
    text = {'type': 'string', 'maxLength': 240}
    if strict:
        action = {'anyOf': [{'type': 'object', 'additionalProperties': False, 'required': ['skill', 'args'],
                             'properties': {'skill': {'type': 'string', 'enum': [n]},
                                            'args': {'type': 'object', 'additionalProperties': False, 'properties': SKILLS[n]['args'],
                                                     'required': SKILLS[n]['required']}}} for n in names]}
    else:
        action = {'type': 'object', 'additionalProperties': False, 'required': ['skill', 'args'],
                  'properties': {'skill': {'type': 'string', 'enum': list(names)}, 'args': {'type': 'object'}}}
    return {'type': 'object', 'additionalProperties': False, 'required': [*FIELDS, 'action'],
            'properties': {**{k: text for k in FIELDS}, 'action': action}}


def skills_text(names, pixels):
    lines = []
    for n in names:
        s = SKILLS[n]
        args = ', '.join(f'{k}{"" if k in s["required"] else "?"}' for k in s['args']) or 'no arguments'
        lines.append(f'- {n} ({args}): {s["doc"].replace("{{PIXELS}}", PIXELS[pixels])}')
    return '\n'.join(lines)


def parse(text):
    """Return (step, None) or (None, reason). Tolerates a code fence or stray text around the JSON object."""
    start, end = text.find('{'), text.rfind('}')
    if start < 0 or end <= start: return None, 'your reply was not a JSON object'
    try: step = json.loads(text[start:end + 1])
    except json.JSONDecodeError as exc: return None, f'your reply was not valid JSON ({exc.msg})'
    action = step.get('action') if isinstance(step, dict) else None
    if not isinstance(action, dict) or not isinstance(action.get('skill'), str):
        return None, 'your reply needs "action": {"skill": ..., "args": {...}}'
    if not isinstance(action.get('args', {}), dict): return None, 'action.args must be an object'
    action.setdefault('args', {})
    return step, None


class Agent:
    def __init__(self, run, publisher, tools, settings):
        import protocol_notes
        self.run, self.publisher, self.tools, self.s = run, publisher, tools, settings
        config = tools.session.config
        task = json.loads((publisher.public/'task/mission.json').read_text())['task']
        self.ledger = Ledger(run, task, no_home=config['task'] in protocol_notes.NO_HOME)
        self.skills = SkillSet(tools, self.ledger, run, settings.get('pixels', 'norm1000'))
        tools.invoke = self.skills.invoke        # the run loop now executes skills; other tool names pass through
        self.client = LocalChat(settings, run, publisher.public)
        self.max_steps = int(settings.get('max_steps_per_round', 6)); self.max_images = int(settings.get('max_images', 3))
        self.schema = step_schema(self.skills.names, settings.get('schema', 'strict') == 'strict') if settings.get('schema', 'strict') != 'none' else None
        manual = (HERE/'MANUAL.txt').read_text().replace('{{ARMS}}', tools.profile['text']['ARMS'])
        manual = manual.replace('{{PIXELS}}', PIXELS[self.skills.pixels]).replace('{{SKILLS}}', skills_text(self.skills.names, self.skills.pixels))
        notes = protocol_notes.text(config['task']) if config.get('protocol_notes') else ''
        self.system = manual + ('\nTask conventions\n' + notes + '\n' if notes else '')
        self.started = time.monotonic(); self.sample = 0

    def elapsed(self):
        import budget
        return time.monotonic() - self.started - budget.credited()

    def images(self):
        packet = self.publisher.current; L = self.ledger
        rgb = lambda view: packet['cameras'][view]['files']['rgb']['path']
        chosen = [('head camera', rgb('head'))]
        if L.overlay: chosen.append(L.overlay)
        for view in L.views:
            if view != 'head': chosen.append((view.replace('_', ' ') + ' camera', rgb(view)))
        for arm, held in L.holding.items():
            if held: chosen.append((f'{arm} wrist camera', rgb(arm + '_wrist')))
        unique = []
        for item in chosen:
            if item[1] not in [u[1] for u in unique]: unique.append(item)
        return unique[:self.max_images]

    def ask(self, text, images):
        """Model call in a thread; the main thread keeps the renderer alive, as the run loop does for CLI calls."""
        import budget
        box = {}
        def work():
            try: box['reply'] = self.client.chat(self.system, text, images, self.schema, credit=budget.credit)
            except BaseException as exc: box['error'] = exc
        thread = threading.Thread(target=work, daemon=True); thread.start()
        pump = self.tools.session.backend.idle_pump
        while thread.is_alive():
            pump(None); time.sleep(.05)
        if 'error' in box: raise box['error']
        return box['reply']

    def save_sample(self, round_index, step, text, images, reply, verdict, action=None):
        self.sample += 1
        row = {'sample': self.sample, 'round': round_index, 'step': step, 'call': reply['tag'],
               'system_sha256': hashlib.sha256(self.system.encode()).hexdigest(), 'text': text,
               'images': [{'label': label, 'path': path} for label, path in images], 'reply': reply['text'],
               'verdict': verdict, 'action': action, 'world_gen': self.ledger.world_gen, 'idle_rounds': self.ledger.idle_rounds}
        with (self.run/'local-policy/samples.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False) + '\n')

    def round(self, round_index):
        L = self.ledger; L.begin_round(round_index, self.publisher.current)
        usage = {'input_tokens': 0, 'output_tokens': 0, 'latency_s': 0.0}; known = True; steps = 0; rejected = 0
        def message():
            return {'backend': 'local_openai_compatible', 'model': self.s['served_model'], 'steps': steps, 'rejected_replies': rejected,
                    'input_tokens': usage['input_tokens'] if known else None, 'output_tokens': usage['output_tokens'] if known else None,
                    'model_latency_s': round(usage['latency_s'], 2), 'token_counts_reported_by_server': known}
        for step in range(self.max_steps):
            images = self.images()
            text = L.card(self.tools, self.skills, self.elapsed(), step, self.max_steps)
            text += '\nIMAGES: ' + '; '.join(f'{i + 1} = {label}' for i, (label, _) in enumerate(images))
            reply = self.ask(text, images); steps += 1
            usage['latency_s'] += reply['latency_s']
            for k in ('input_tokens', 'output_tokens'):
                if reply[k] is None: known = False
                else: usage[k] += reply[k]
            parsed, error = parse(reply['text'])
            if not error:
                skill, args = parsed['action']['skill'], parsed['action']['args']
                error = self.skills.check(skill, args)
            if error:
                rejected += 1; L.reject(error); self.save_sample(round_index, step, text, images, reply, 'rejected: ' + error)
                continue
            self.save_sample(round_index, step, text, images, reply, 'accepted', {'skill': skill, 'args': args})
            if skill in READ_ONLY:
                self.skills.invoke(skill, args)
                continue
            report = {'observation': str(parsed.get('seen', '')), 'judgement': str(parsed.get('think', '')),
                      'uncertainty': str(parsed.get('unsure', '')), 'needed_information': str(parsed.get('need', '')),
                      'next_action': f'{skill} {json.dumps(args, ensure_ascii=False)}', 'verification': str(parsed.get('check', '')),
                      'previous_result': str(parsed.get('last', ''))}
            return {'output': {'report': report, 'tool_calls': [{'name': skill, 'arguments': json.dumps(args)}]}, 'message': message()}
        # No robot action was chosen within the step limit: the round is spent on a fresh look.
        report = {'observation': '', 'judgement': 'no robot action was chosen within the step limit of this round',
                  'uncertainty': '', 'needed_information': '', 'next_action': 'look (inserted by the harness)',
                  'verification': '', 'previous_result': ''}
        return {'output': {'report': report, 'tool_calls': [{'name': 'look', 'arguments': json.dumps({'views': ['head']})}],
                           'harness_inserted_action': True}, 'message': message()}


_agent = None


def settings_for(run):
    return json.loads((run/'local-policy.json').read_text())


def policy_call(run, publisher, tools, round_index, feedback, smoke=False, context=None, conversation=None):
    """Drop-in for formal_cli.policy_call. `feedback` and `context` are not needed: skill results and the budget are
    already in the ledger. Single-run memory (`conversation`) is a CLI feature and is not supported here."""
    global _agent
    if smoke: raise ValueError('the interface smoke mode is written for the CLI policies; use --mode formal with a local policy')
    if conversation is not None: raise ValueError('--single-run-memory-hindsight is not supported with a local policy')
    if _agent is None: _agent = Agent(run, publisher, tools, settings_for(run))
    result = _agent.round(round_index)
    (run/'calls').mkdir(exist_ok=True)
    (run/'calls'/f'{round_index:03d}.json').write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result

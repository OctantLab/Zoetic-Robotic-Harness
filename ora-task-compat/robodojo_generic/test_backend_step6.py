"""T2 step 6: the per-step physics record subscribes to the host face of the backend instead of wrapping the simulator's
step function itself; object poses and raw camera frames are read through the host face. The reference below is the
Recorder constructor and blocks() as they were until v0.4.19, kept verbatim; both must write the same rows."""
import gzip
import hashlib
import json
import re
import time
import types
from pathlib import Path

import backend_isaac as B
import formal_execution as FE
import private_marker

HERE = Path(__file__).resolve().parent


class OldRecorder(FE.Recorder):
    def __init__(self, run, session):
        self.run, self.session = run, session; self.active = None; self.started = time.monotonic(); self.last = 0; self.count = 0
        self.private = gzip.open(run/'private-physics.jsonl.gz', 'wt'); self.chain = '0'*64; self.steps = 0; self.errors = []
        (run/'motion-frames').mkdir()
        original = session.environment.sim_step
        def step(*a, **k):
            out = original(*a, **k)
            if self.active:
                row = {'step': session.backend.physics_step(), 'action_id': self.active, 'blocks': self.blocks(),
                       'robot': session.backend.proprioception(), 'previous_sha256': self.chain}
                private_marker.tag(row, 'private_physics')
                data = json.dumps(row, sort_keys=True, separators=(',', ':'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
                self.chain = hashlib.sha256(data.encode()).hexdigest(); self.private.write(data + '\n'); self.steps += 1
                self.take()
            return out
        session.environment.sim_step = step

    def blocks(self):
        lm = self.session.environment.scene_manager.layout_manager; rows = []
        if not hasattr(self, '_labels'):
            self._labels = []
            for label in lm.get_labels_by_prefix(0, ''):
                try:
                    lm.get_instance_pose(label=label, env_idx=0); self._labels.append(label)
                except Exception: pass
        def arr(v):
            v = v.detach().cpu().numpy() if hasattr(v, 'detach') else v
            return [float(x) for x in (v.reshape(-1) if hasattr(v, 'reshape') else v)]
        for label in self._labels:
            try:
                pos, quat = lm.get_instance_pose(label=label, env_idx=0)
                rows.append({'label': label, 'position_m': arr(pos), 'orientation_wxyz': arr(quat)})
            except Exception: pass
        return rows


def world():
    """Fake simulator: a step counter, three objects (one cannot be read, one disappears later) and an earlier hook."""
    state = {'step': 0, 'order': [], 'gone': False}
    def pose(label, env_idx):
        if label == 'broken' or (label == 'late' and state['gone']): raise RuntimeError('no pose')
        return [state['step'] * .001, 1., len(label)], [1., 0., 0., state['step'] * .01]
    layout = types.SimpleNamespace(get_labels_by_prefix=lambda env, prefix: ['cube', 'broken', 'late'], get_instance_pose=pose)
    def sim_step(*a, **k):
        state['step'] += 1; state['order'].append('sim'); return ('stepped', a, k)
    env = types.SimpleNamespace(sim_step=sim_step, scene_manager=types.SimpleNamespace(layout_manager=layout),
                                get_obs=lambda: {'frame': state['step']})
    session = types.SimpleNamespace(environment=env, _clock=lambda: state['step'],
                                    _proprioception=lambda: {'end_effectors': {'left': {'q': [state['step'] * .5]}}})
    policy, host = B.attach(session)
    inner = env.sim_step                                   # a hook installed before the recorder (B601 drive diagnostics)
    def diagnostics(*a, **k):
        out = inner(*a, **k); state['order'].append('diagnostics'); return out
    env.sim_step = diagnostics
    return session, host, state


def record(make, tmp):
    session, host, state = world(); tmp.mkdir(); recorder = make(tmp, session, host); taken = []
    recorder.take = lambda force=False: taken.append((state['step'], force)) or state['order'].append('take')
    returned = []
    for index in range(12):
        if index == 2: recorder.active = 'act-1'
        if index == 6: recorder.active = None
        if index == 8: recorder.active = 'act-2'; state['gone'] = True
        returned.append(session.environment.sim_step(render=index % 2 == 0))
    recorder.private.close()
    rows = [json.loads(line) for line in gzip.open(tmp/'private-physics.jsonl.gz', 'rt')]
    return rows, recorder.chain, recorder.steps, taken, state['order'], returned


def test_same_rows_as_the_wrapper_the_recorder_had(tmp_path):
    old = record(lambda run, session, host: OldRecorder(run, session), tmp_path/'old')
    new = record(lambda run, session, host: FE.Recorder(run, session, host), tmp_path/'new')
    assert new == old
    rows, chain, steps, taken, order, returned = new
    assert steps == 8 and [r['action_id'] for r in rows] == ['act-1']*4 + ['act-2']*4
    assert [b['label'] for b in rows[0]['blocks']] == ['cube', 'late'] and [b['label'] for b in rows[-1]['blocks']] == ['cube']
    assert order[:7] == ['sim', 'diagnostics', 'sim', 'diagnostics', 'sim', 'diagnostics', 'take']   # earlier hook first, then the record
    assert returned[0][0] == 'stepped' and returned[0][2] == {'render': True}


def test_callbacks_run_after_the_step_in_priority_then_subscription_order():
    session, host, state = world(); seen = []
    host.subscribe_physics(lambda: seen.append('b'), priority=5)
    wrapped = session.environment.sim_step
    host.subscribe_physics(lambda: seen.append('c'), priority=5)
    host.subscribe_physics(lambda: seen.append('a'), priority=1)
    assert session.environment.sim_step is wrapped            # wrapped once, at the first subscription
    session.environment.sim_step(); session.environment.sim_step()
    assert seen == ['a', 'b', 'c', 'a', 'b', 'c'] and state['order'] == ['sim', 'diagnostics', 'sim', 'diagnostics']


def test_host_reads_are_the_calls_the_recorder_made():
    session, host, state = world()
    assert host.camera_frames() == {'frame': 0}
    assert [b['label'] for b in host.object_poses()] == ['cube', 'late']
    state['gone'] = True
    assert [b['label'] for b in host.object_poses()] == ['cube'] and host._labels == ['cube', 'late']   # label list fixed at first call


def test_step_function_is_wrapped_only_in_the_backend_and_the_start_up_adapter():
    hits = {p.name for p in HERE.glob('*.py') if not p.name.startswith('test_') and re.search(r'\.sim_step\b', p.read_text())}
    assert hits == {'backend_isaac.py', 'adapter.py'}        # adapter.py: temporary wrap during the start-up layout stability check
    source = (HERE / 'formal_execution.py').read_text()
    assert 'layout_manager' not in source and 'environment.get_obs' not in source and 'subscribe_physics(self.on_step)' in source
    assert B.HOST_COVERAGE['physics_record'].startswith('in_backend') and B.HOST_COVERAGE['motion_camera'].startswith('in_backend')

"""T2 steps 2-3 offline tests: time, budget and robot-state reads go through ``session.backend``.

Run: see test_backend.py. No simulator.

(a) A static scan of every non-test module here: direct reads of the PhysX step (``._clock(``), the ORA proprioception
    (``._proprioception(``), the native tick counter / limit (``take_action_cnt``, ``step_lim``) and the joint feedback
    buffers (``joint_vel``, ``applied_torque``) may appear only in backend_isaac.py or on the allow-list below. Every
    allow-list entry says why it stays, and must still match (a stale entry fails too).
(b) With a fake session, the new accessors return exactly what the old expressions returned (the old expressions are
    written out here verbatim from harness-v0.4.14).
"""
import json
import re
from copy import deepcopy
from pathlib import Path

import pytest

import backend_isaac as B
import backend_protocol as P

HERE = Path(__file__).resolve().parent
torch = pytest.importorskip('torch')
from test_backend import _session  # noqa: E402  (same fake session as the step-1 tests)

PATTERNS = {'clock': r'\._clock\(', 'proprioception': r'\._proprioception\(', 'take_action_cnt': r'\btake_action_cnt\b',
            'step_lim': r'\bstep_lim\b', 'joint_vel': r'\bjoint_vel\b', 'applied_torque': r'\bapplied_torque\b'}
EXEMPT = {'backend_isaac.py', 'backend_protocol.py'}

#: file -> {substring of the matching line: (number of matching lines, reason)}.
ALLOWED = {
    # --- writes (later steps) ---------------------------------------------------------------------------------------
    'formal_worker.py': {
        '_original_limit=int(_env.step_lim)': (1, 'episode limit set-up (A12, EpisodeLimits, later step): reads the limit it then rewrites'),
        '_env.step_lim=int(round(': (1, 'WRITE: scales the episode tick limit (A12)'),
        'session.native_action_limit=int(_env.step_lim)': (1, 'WRITE: session copies of the scaled limit (A12)'),
        "'applied':int(_env.step_lim)": (1, 'host record of the limit just written (motion-options.json), part of the A12 block'),
        '# v0.4.0 scaled only environment.step_lim': (1, 'comment'),
    },
    'cloth_bench.py': {
        'env.take_action_cnt[0] = 0': (1, 'WRITE: bench resets the tick counter (D1, HostPrivate.bench)'),
        'session._proprioception()': (1, 'bench mode (D*), host-only script; not in the step-2/3 file list'),
    },
    'calibration_bench.py': {
        'take_action_cnt[0] = 0': (1, 'WRITE: bench resets the tick counter (D1, HostPrivate.bench)'),
        'self.s._proprioception()': (1, 'bench mode (D*), host-only script; not in the step-2/3 file list'),
        'self.s._clock()': (11, 'bench timing (D*), host-only script; not in the step-2/3 file list'),
        'session._clock()': (2, 'bench timing (D*), host-only script; not in the step-2/3 file list'),
    },
    # --- host scoring: per-tick terminal rule (A2, HostPrivate.scoring / EpisodeLimits, step 7) ----------------------
    'formal_execution.py': {
        'if int(self.env.take_action_cnt[0])>=int(self.env.step_lim):': (1, 'OfflineEvaluation.public_budget_only, installed as '
            'env.advance_official_terminal and run by ORA every tick: host scoring/terminal rule, moves in step 7'),
    },
    # --- before backend_isaac.attach --------------------------------------------------------------------------------
    'adapter.py': {
        'before=self._clock()': (1, 'reset camera retry inside session start/reset (B4), runs before attach; stays in the backend'),
        'if self._clock()!=before': (1, 'same block as above'),
    },
    # --- host check scripts, not in the step-2/3 file list -------------------------------------------------------------
    'acceptance_checks.py': {
        'session._proprioception()': (1, 'acceptance script helper (host check); A26 lists it, left for a later step'),
    },
    'mechanism_checks.py': {
        'session._proprioception()': (1, 'mechanism script helper (host check)'),
        'session._clock()': (6, 'mechanism checks assert the raw PhysX step is unchanged (host self-check of B4)'),
    },
    # --- text only --------------------------------------------------------------------------------------------------
    'launch_formal.py': {
        "original native tick limit (step_lim)": (1, 'help text'),
        'Original RoboDojo episodes end after step_lim': (1, 'comment'),
    },
}


def _matches():
    found = {}
    for path in sorted(HERE.glob('*.py')):
        if path.name.startswith('test_') or path.name in EXEMPT: continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            hits = [name for name, rx in PATTERNS.items() if re.search(rx, line)]
            if hits: found.setdefault(path.name, []).append((number, line.strip(), hits))
    return found


def test_direct_simulator_reads_only_on_the_allow_list():
    found = _matches(); problems = []
    for name, rows in found.items():
        allowed = ALLOWED.get(name, {}); used = {needle: 0 for needle in allowed}
        for number, line, hits in rows:
            needle = next((n for n in allowed if n in line), None)
            if needle is None: problems.append(f'{name}:{number}: {hits} not allowed: {line[:140]}')
            else: used[needle] += 1
        problems += [f'{name}: allow-list entry {n!r} matched {used[n]} lines, expected {count}'
                     for n, (count, _) in allowed.items() if used[n] != count]
    problems += [f'{name}: allow-list entry for a file with no matching line' for name in ALLOWED if name not in found]
    assert problems == []


def test_migrated_modules_have_no_direct_reads_at_all():
    """The step-2/3 modules: tool layer, execution channel, executor, coordinator time/budget reads."""
    found = _matches()
    for name in ('formal_io.py', 'formal_tools.py', 'program_tools.py', 'line_motion.py', 'composite_tools.py', 'pinch_tools.py'):
        assert name not in found, found.get(name)
    # formal_execution keeps only the per-tick scoring rule; formal_worker only the limit set-up / writes
    assert [hits for _, _, hits in found['formal_execution.py']] == [['take_action_cnt', 'step_lim']]
    assert all('_env.step_lim' in line or line.startswith('#') for _, line, _ in found['formal_worker.py'])


def test_new_accessors_are_part_of_the_protocol():
    b = B.IsaacRobodojoBackend(_session())
    assert {'physics_step', 'backend_seconds'} <= set(P.POLICY_METHODS) and set(B.COVERAGE) == set(P.POLICY_METHODS)
    assert isinstance(b, P.PolicyBackend)


class _CountingSession:
    """Records every simulator-side read the backend makes."""
    def __init__(self, step, used, limit):
        self.calls = []; self._step = step
        session = self

        class Env:
            @property
            def take_action_cnt(self): session.calls.append('take_action_cnt'); return [used]

            @property
            def step_lim(self): session.calls.append('step_lim'); return limit
        self.environment = Env(); self.config = {}

    def _clock(self):
        self.calls.append('_clock'); return self._step


@pytest.mark.parametrize('step', [0, 1, 7, 250, 12345, 99999, 1234567, 2 ** 31 + 5])
def test_physics_step_and_backend_seconds_equal_the_old_expressions(step):
    s = _session(); s._state['step'] = step; b = B.IsaacRobodojoBackend(s)
    old_step = s._clock()                       # formal_execution / program_tools / formal_tools / formal_worker
    old_seconds = s._clock() * .004             # formal_io.publish, Recorder.take
    assert b.physics_step() == old_step and type(b.physics_step()) is type(old_step) is int
    assert b.backend_seconds() == old_seconds and repr(b.backend_seconds()) == repr(old_seconds)
    assert b.clock().physics_step == old_step and b.clock().backend_s == old_seconds
    # formal_tools.invoke: round((session._clock()-c0)*.004, 3) with c0 taken earlier
    c0 = b.physics_step(); s._state['step'] = step + 1237
    assert round((b.physics_step() - c0) * .004, 3) == round((s._clock() - c0) * .004, 3)


def test_physics_step_reads_only_the_physx_counter():
    s = _CountingSession(4242, 3, 10)
    b = B.IsaacRobodojoBackend(s)
    b.physics_step(); b.backend_seconds()
    assert s.calls == ['_clock', '_clock']      # one underlying read each, as the old expressions; no tick counter


@pytest.mark.parametrize('used,limit', [(0, 1600), (37, 1600), (1599, 1600), (1600, 1600), (1700, 1600), (5, 0)])
def test_budget_equals_the_old_tick_expressions(used, limit):
    s = _session(); s.environment.take_action_cnt[0] = used; s.environment.step_lim = limit
    env = s.environment; b = B.IsaacRobodojoBackend(s).budget()
    # formal_io.publish
    assert b.ticks_left == max(0, int(env.step_lim) - int(env.take_action_cnt[0]))
    # formal_worker run_status
    assert (b.ticks_used, b.ticks_allowed) == (int(env.take_action_cnt[0]), int(env.step_lim))
    # line_motion.stream (may be negative; only max(1, .) of it is used)
    assert b.ticks_allowed - b.ticks_used == int(env.step_lim) - int(env.take_action_cnt[0])
    assert type(b.ticks_left) is type(b.ticks_used) is type(b.ticks_allowed) is int


def _old_formal_io_feedback(session, record):
    """formal_io.Publisher.publish, harness-v0.4.14, verbatim."""
    manager = session.environment.robot_manager
    for arm, robot in session.robots.items():
        art = manager.robot_key[manager.robot_list.index(robot)]
        state = record['proprioception']['end_effectors'][arm]
        for kind, ids in (('arm', robot.arm_joint_indices), ('gripper', robot.gripper_joint_indices)):
            state[kind + '_joint_velocity'] = art.data.joint_vel[0, ids].detach().cpu().tolist()
            state[kind + '_applied_drive_effort'] = art.data.applied_torque[0, ids].detach().cpu().tolist()
        state['additional_feedback_source'] = {'velocity': 'live simulated joint velocities; rad/s arm, m/s fingers',
            'effort': 'simulator applied actuator effort buffer; Nm arm, N fingers; not calibrated fingertip force'}


@pytest.mark.parametrize('preexisting', [False, True])
def test_joint_feedback_merge_is_byte_identical_to_the_old_block(preexisting):
    s = _session(); b = B.IsaacRobodojoBackend(s)
    for arm, art in s._arts.items():   # non-trivial floats, different per arm
        art.data.joint_vel = torch.tensor([[.1 * i + (.013 if arm == 'left' else -.29) for i in range(8)]], dtype=torch.float32) / 3
        art.data.applied_torque = torch.tensor([[-1.7 ** i for i in range(8)]], dtype=torch.float32)
    base = {'end_effectors': s._proprioception()['end_effectors'], 'single_arm': False}
    if preexisting:   # a key the new block also writes, already present: position must be kept in both versions
        for arm in base['end_effectors']: base['end_effectors'][arm]['arm_joint_velocity'] = 'stale'
    old = {'proprioception': deepcopy(base)}; new = {'proprioception': deepcopy(base)}
    _old_formal_io_feedback(s, old)
    for arm, joint in b.joint_feedback().items(): new['proprioception']['end_effectors'][arm].update(joint)   # formal_io now
    assert json.dumps(new) == json.dumps(old)                 # same values and the same key order (packet.json is not sorted)
    for arm in old['proprioception']['end_effectors']:
        assert list(new['proprioception']['end_effectors'][arm]) == list(old['proprioception']['end_effectors'][arm])


def test_proprioception_forwards_the_same_call():
    s = _session(); b = B.IsaacRobodojoBackend(s)
    assert b.proprioception() == s._proprioception()
    calls = []; original = s._proprioception
    s._proprioception = lambda: calls.append(1) or original()
    b.proprioception(); assert calls == [1]                  # looked up on the session at call time, called once


def test_migrated_call_sites_see_an_attached_backend(tmp_path):
    """The switched code fails loudly (AttributeError) on a session without a backend: no silent fallback."""
    import types
    from formal_execution import ActionChannel
    bare = _session(); assert not hasattr(bare, 'backend')
    with pytest.raises(AttributeError): ActionChannel(tmp_path, bare).hold_measured(['left'])
    from formal_tools import TaskTools
    fake = types.SimpleNamespace(run=tmp_path, session=types.SimpleNamespace(_clock=lambda: 1),
                                 publisher=types.SimpleNamespace(started=0.), _invoke_policy=lambda n, a: {})
    with pytest.raises(AttributeError): TaskTools.invoke(fake, 'x', {})

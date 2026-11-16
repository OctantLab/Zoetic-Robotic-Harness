"""A backend without a simulator (T2 step 15). Pure CPU: numpy and scipy only; no Isaac, ORA or GPU import.

What it is for: to show that the tool layer, the execution channel's stop rule and the line executor run against the
narrow protocol alone, and to try a capability set that a real robot would report (no pause between actions, no scene
read, no scoring, no scripted opponent). It is not a physics model and proves nothing about a real robot's behaviour.

The robot is a gantry: the six "joints" of an arm are the pose of its controlled point (x, y, z in metres and a
rotation vector in radians), so forward and inverse kinematics are exact. Each control period a joint moves towards
its commanded value by at most ``RATE`` and never below ``floor_z`` (something solid: the arm stalls there).
"""
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

import backend_protocol as P
from motion_options import MotionOptions

RATE = .08
#: Capabilities a real robot cell is expected to report (design note 3.4). Used by the tests as "the real-robot set".
REAL_ROBOT = ('stream_joint_targets', 'hold_measured', 'depth_camera', 'effort_feedback', 'kinematics_local', 'emergency_stop')
SIMULATOR = ('pause_between_actions', 'stream_joint_targets', 'hold_measured', 'depth_camera', 'effort_feedback',
             'kinematics_local', 'episode_reset')
COVERAGE = {name: 'fake' for name in P.POLICY_METHODS}
JOINTS = ['x', 'y', 'z', 'rx', 'ry', 'rz']
LIMITS = [[-2., 2.], [-2., 2.], [0., 3.], [-math.pi, math.pi], [-math.pi, math.pi], [-math.pi, math.pi]]


def _pose(q):
    return [float(v) for v in q[:3]] + [float(v) for v in Rotation.from_rotvec(q[3:6]).as_quat()]


class FakeKinematics:
    def __init__(self, backend):
        self._b = backend

    def joint_names(self, arm): return list(JOINTS)
    def other_arm(self, arm): return next((a for a in self._b.arms if a != arm), None)
    def measured_joints(self, arm): return [float(v) for v in self._b.q[arm]]
    def limits(self, arm): return [list(row) for row in LIMITS]
    def local_jump_limit(self): return None
    def global_jump_limit(self): return 4 * math.pi
    def base_origin(self, arm): return list(self._b.base[arm])
    def fk(self, arm, joints): return _pose(np.asarray(joints, float))

    def _inverse(self, pose):
        return [float(v) for v in pose[:3]] + [float(v) for v in Rotation.from_quat(pose[3:7]).as_rotvec()]

    def ik_candidates(self, arm, current, pose):
        return {'joint_names': list(JOINTS), 'solutions': [self._inverse(pose)]}

    def select(self, arm, *, candidates, current, limits, target, jump_limit_rad, path_clearance,
               canonical_jump_limit_rad=None, screens_other_arm=False):
        q = np.asarray(candidates['solutions'][0], float); bounds = np.asarray(limits, float); current = np.asarray(current, float)
        out = {'joint_names': list(JOINTS), 'joint_limits': bounds.tolist(), 'candidates': [], 'joint_target': None,
               'joint_delta_rad': None, 'ik_selection': {'outcome': 'no_solution'}}
        if np.any(q < bounds[:, 0]) or np.any(q > bounds[:, 1]):
            out['ik_selection'] = {'outcome': 'joint_limit'}; out['candidates'] = [{'rejection': 'joint_limit'}]; return out
        evidence = path_clearance(q.tolist())
        if evidence.get('status') != 'clear':
            out['ik_selection'] = {'outcome': 'self_collision_path'}
            out['candidates'] = [{'rejection': 'self_collision_path', 'path_clearance': evidence}]; return out
        delta = float(np.max(np.abs(q - current)))
        out.update(joint_target=q.tolist(), joint_delta_rad=delta, candidates=[{'rejection': None, 'path_clearance': evidence}],
                   ik_selection={'outcome': 'admitted' if delta <= jump_limit_rad else 'joint_jump'})
        return out

    def solve(self, arm, pose, **options):
        screen, _ = self.path_screen(arm)
        solved = self.select(arm, candidates=self.ik_candidates(arm, self._b.q[arm], pose), current=self._b.q[arm], limits=LIMITS,
                             target=pose, jump_limit_rad=4 * math.pi, path_clearance=lambda q: screen(self._b.q[arm], q))
        return {**solved, 'ik_status': 'Success' if solved['ik_selection']['outcome'] == 'admitted' else 'Failed'}

    def path_screen(self, arm, **options):
        """The only obstacle a gantry has: declared keep-out boxes ((lo xyz), (hi xyz)) the controlled point may not enter."""
        def screen(q0, q1):
            a, b = np.asarray(q0, float)[:3], np.asarray(q1, float)[:3]
            for lo, hi in self._b.keep_out:
                for f in np.linspace(0., 1., 11):
                    p = a + (b - a) * f
                    if np.all(p >= np.asarray(lo)) and np.all(p <= np.asarray(hi)):
                        return {'status': 'self_collision', 'min_clearance_m': -.001, 'limiting_pair': ['controlled_point', 'keep_out_box']}
            return {'status': 'clear', 'min_clearance_m': .05}
        return screen, self.other_arm(arm)

    def self_model(self, arm):
        screen, _ = self.path_screen(arm)
        class Model:
            def clearance(_, q):
                evidence = screen(q, q)
                return evidence['min_clearance_m'], tuple(evidence.get('limiting_pair') or ('none', 'none'))
        return Model()

    def inter_arm_screen(self):
        class Screen:
            minimum_clearance_m = .05
            def clearance(_, joints):
                (a, qa), (b, qb) = list(joints.items())[:2]
                return float(np.linalg.norm(np.asarray(qa, float)[:3] - np.asarray(qb, float)[:3])), [a, b]
        return Screen()

    def pose_error(self, a, b):
        distance = float(np.linalg.norm(np.asarray(a[:3], float) - np.asarray(b[:3], float)))
        angle = float((Rotation.from_quat(a[3:7]).inv() * Rotation.from_quat(b[3:7])).magnitude())
        return distance, angle

    def pose_arrival(self, pose):
        def arrived(ee):
            distance, angle = self.pose_error(pose, ee['pose_xyz_xyzw'])
            return distance <= .01 and angle <= .05
        return arrived

    def workspace_violation(self, pose, bounds):
        for axis, value in zip('xyz', pose[:3]):
            low, high = (bounds or {}).get(axis, (-math.inf, math.inf))
            if not low <= value <= high: return axis
        return None


class FakeBackend:
    kind = 'fake_gantry'

    def __init__(self, capabilities=SIMULATOR, arms=('left', 'right'), ticks_allowed=1000, config=None):
        unknown = set(capabilities) - set(P.CAPABILITIES)
        if unknown: raise ValueError(f'unknown capability names: {sorted(unknown)}')
        self._capabilities = set(capabilities); self.arms = tuple(arms); self.config = dict(config or {})
        self.q = {arm: np.array([.3 * i, 0., 1., 0., 0., 0.]) for i, arm in enumerate(self.arms)}
        self.base = {arm: [.3 * i, -.4, .8] for i, arm in enumerate(self.arms)}
        self._home = {arm: self.q[arm].copy() for arm in self.arms}
        self.target = {arm: self.q[arm].copy() for arm in self.arms}
        self.fingers = {arm: [.04, .04] for arm in self.arms}; self.directive = {arm: 1. for arm in self.arms}
        self.pose_targets = {}; self.keep_out = []; self.floor_z = None
        self.ticks = 0; self.ticks_allowed = int(ticks_allowed); self._stop = None; self._aborted = None
        self.motion = MotionOptions(); self.motion.set_table_plane({'table_top_z_m': .765, 'kind': 'declared_cell_constant', 'source': 'fake cell'})
        self._kinematics = FakeKinematics(self); self._strategy = None; self.backtrack = []

    # --- description ---------------------------------------------------------------------------------------------------
    def has(self, capability):
        if capability not in P.CAPABILITIES: raise ValueError(f'unknown capability name: {capability}')
        return capability in self._capabilities

    def _require(self, capability):
        if not self.has(capability): raise P.CapabilityUnavailable(capability, self.kind, 'not offered by this backend')

    def describe(self):
        available = {name: name in self._capabilities for name in P.CAPABILITIES}
        return {'protocol': P.PROTOCOL_VERSION, 'backend_id': 'fake_gantry', 'kind': self.kind, 'embodiment': 'gantry',
                'task': self.config.get('task'), 'mode': 'unit', 'arms': list(self.arms), 'cameras': [],
                'control_period_s': P.CONTROL_PERIOD_S, 'physics_step_s': None,
                'time_model': 'paused_between_actions' if self.has('pause_between_actions') else 'free_running',
                'capabilities': P.capability_table(available), 'coverage': dict(COVERAGE)}

    # --- observation and state ---------------------------------------------------------------------------------------
    def observe(self, destination):
        return {'destination': str(destination), 'cameras': {}}, []

    def proprioception(self):
        return {'end_effectors': {arm: {'pose_xyz_xyzw': _pose(self.q[arm]), 'arm_joint_qpos': self.q[arm].tolist(),
                                        'gripper': float(self.directive[arm]), 'gripper_finger_qpos': list(self.fingers[arm])}
                                  for arm in self.arms}}

    def joint_feedback(self):
        self._require('effort_feedback')
        return {arm: {'arm_joint_velocity': [0.] * 6, 'arm_applied_drive_effort': [0.] * 6} for arm in self.arms}

    # --- time and budget ---------------------------------------------------------------------------------------------
    def physics_step(self):
        """Control-cycle counter x 10, the unit the harness records as 'physics steps' (no physics engine here)."""
        return self.ticks * 10

    def backend_seconds(self): return self.ticks * P.CONTROL_PERIOD_S

    def clock(self):
        return P.BackendTime(ticks=self.ticks, backend_s=self.backend_seconds(), wall_unix_s=time.time(),
                             kind='sim_physics' if self.has('pause_between_actions') else 'robot_monotonic', physics_step=self.physics_step())

    def budget(self):
        return P.EpisodeBudget(ticks_used=self.ticks, ticks_allowed=self.ticks_allowed, original_ticks_allowed=self.ticks_allowed,
                               scale=1., kind='native_control_ticks')

    # --- control -----------------------------------------------------------------------------------------------------
    def arm_key(self, arm): return f'{arm}_arm'

    def _tick(self, control):
        for arm in self.arms:
            command = control.get(self.arm_key(arm))
            if command is not None: self.target[arm] = np.asarray(command['position'], float)
            step = np.clip(self.target[arm] - self.q[arm], -RATE, RATE); q = self.q[arm] + step
            if self.floor_z is not None: q[2] = max(q[2], self.floor_z)
            self.q[arm] = q
        self.ticks += 1

    def run_control(self, *, action_id, control, held_targets=None, journal=None, tracking=None, segment=None, reached, budget):
        self._require('stream_joint_targets')
        stop = self._stop
        if stop is not None and stop.stopped: return 0
        used = 0
        # v0.4.32 (Codex review F10): an aborted task run does not move, neither on entry nor on a later tick.
        while used < budget and self.ticks < self.ticks_allowed and not self._aborted:
            self._tick(control); used += 1
            if journal is not None: journal.append({'segment': segment, 'tick': self.ticks})
            measured = self.proprioception()['end_effectors']
            if (stop is not None and stop.tick()) or reached(measured): break
        return used

    def guard_control(self, stop): self._stop = stop
    def pose_strategy_installed(self): return self._strategy is not None

    def route_pose_targets(self, name, applies, executor):
        if self._strategy is not None: raise RuntimeError('a pose-target strategy is already registered')
        self._strategy = (name, applies, executor)

    def hold(self, arms, parts='arm'):
        self._require('hold_measured')
        if parts not in ('arm', 'gripper', 'both'): raise ValueError("parts must be 'arm', 'gripper' or 'both'")
        for arm in arms:
            if parts in ('arm', 'both'): self.target[arm] = self.q[arm].copy()
        return self.proprioception()['end_effectors']

    def retain_arm_target(self, arm, joints): self.target[arm] = np.asarray(joints, float)
    def record_pose_target(self, arm, pose): self.pose_targets[arm] = [float(v) for v in pose]
    def gripper_directive(self, arm): return float(self.directive[arm])
    def pose_list(self, target): return [float(v) for v in target]
    def remember_backtrack(self, before, arms): self.backtrack.append((list(arms), before))

    # --- waiting for the model ---------------------------------------------------------------------------------------
    def idle_begin(self): return P.IdleToken(physics_step=self.physics_step(), wall_s=time.monotonic())
    def idle_pump(self, token): return None

    def idle_end(self, token):
        steps = self.physics_step() - token.physics_step
        return P.IdleReport(physics_advanced=steps != 0, physics_steps=steps, seconds=time.monotonic() - token.wall_s,
                            max_joint_drift_rad=None if self.has('pause_between_actions') else 0.)

    # --- robot model, work cell, task ----------------------------------------------------------------------------------
    def kinematics(self):
        self._require('kinematics_local'); return self._kinematics

    def workcell(self):
        return {'table_plane': dict(self.motion.table_plane), 'workspace_bounds_m': self.config.get('workspace_bounds_m'),
                'robot_base_offset_m': None}

    def home(self, arm): return {'joints': self._home[arm].tolist(), 'pose': _pose(self._home[arm])}
    def task_instruction(self): return str(self.config.get('instruction', ''))

    def task_events(self):
        self._require('scripted_task_events')
        class Events:
            def opponent_turns(_): return 0
            def opponent_queue_len(_): return 0
        return Events()

    def scene_access(self, host_bench=False):
        raise P.CapabilityUnavailable('scene_truth', self.kind, 'there is no simulator scene to read')

    def task_source_root(self):
        raise P.CapabilityUnavailable('scene_truth', self.kind, 'there are no simulator task sources')

    # --- lifecycle ---------------------------------------------------------------------------------------------------
    def status(self): return {'phase': 'aborted' if self._aborted else 'running', 'terminal': self.is_terminal}

    @property
    def is_terminal(self): return bool(self._aborted) or self.ticks >= self.ticks_allowed

    def abort(self, reason): self._aborted = str(reason)


class FakeSession:
    """The little a session still has to be for the executor and the tools: a config, the arm names and the backend."""
    def __init__(self, backend, config=None):
        self.backend = backend; self.config = dict(config or backend.config); self.robots = {arm: None for arm in backend.arms}

    @property
    def is_terminal(self): return self.backend.is_terminal

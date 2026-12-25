"""Narrow backend protocol (T2 step 1). Pure Python: no simulator, ORA or GPU imports.

Two faces of one backend:

* ``PolicyBackend``  what the tool layer and the execution channel may use. A real robot can implement it.
* ``HostPrivate``    what only the coordinator (formal_worker) holds: scoring, per-step physics record, simulator direct
                     read. Never passed into TaskTools.

Step 1 only defines the types and adds a forwarding backend (backend_isaac.py). No caller is switched yet, so behaviour is
unchanged. Later steps move the call sites over one group at a time (design: collab/notes/20261111-claude-T2-后端协议设计草案.md).

Time has two clocks that are never mixed: backend time (simulation: physics step x 0.004 s; real robot: driver monotonic
clock) and wall time. A "tick" is always one 0.04 s control period.
"""
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

PROTOCOL_VERSION = 'zoetic.backend.v0'
CONTROL_PERIOD_S = 0.04
PHYSICS_STEP_S = 0.004

#: Capability names a backend reports in describe()['capabilities'].
CAPABILITIES = ('pause_between_actions', 'stream_joint_targets', 'hold_measured', 'depth_camera', 'effort_feedback',
                'kinematics_local', 'episode_reset', 'scene_truth', 'official_scoring', 'physics_record',
                'scripted_task_events', 'host_bench_override', 'emergency_stop')

#: Methods of the policy face, in the order of the design note.
POLICY_METHODS = ('describe', 'observe', 'proprioception', 'joint_feedback', 'clock', 'budget', 'run_control', 'hold',
                  'idle_begin', 'idle_pump', 'idle_end', 'kinematics', 'workcell', 'status', 'abort',
                  'physics_step', 'backend_seconds', 'retain_arm_target', 'guard_control',
                  'pose_strategy_installed', 'route_pose_targets',
                  # steps 9-12
                  'has', 'home', 'record_pose_target', 'gripper_directive', 'pose_list', 'remember_backtrack',
                  'task_instruction', 'task_events', 'scene_access', 'task_source_root')

#: Methods of the kinematics handle (T2 step 10); robot only, no scene objects.
KINEMATICS_METHODS = ('joint_names', 'other_arm', 'measured_joints', 'limits', 'local_jump_limit', 'global_jump_limit',
                      'base_origin', 'fk', 'ik_candidates', 'select', 'solve', 'path_screen', 'self_model',
                      'inter_arm_screen', 'pose_error', 'pose_arrival', 'workspace_violation')


class CapabilityUnavailable(RuntimeError):
    """The backend does not have this capability. Tools report ``code`` unchanged; nothing degrades silently."""

    def __init__(self, capability, backend_kind, reason=''):
        self.capability, self.backend_kind, self.reason = str(capability), str(backend_kind), str(reason)
        self.code = f'capability_unavailable:{self.capability}'
        super().__init__(f'{self.code} on backend {self.backend_kind}' + (f' ({self.reason})' if self.reason else ''))


@dataclass(frozen=True)
class BackendTime:
    ticks: int                 # native control periods executed in this episode
    backend_s: float           # simulation: physics step x 0.004 s; real robot: driver clock since episode start
    kind: str                  # 'sim_physics' | 'robot_monotonic'
    wall_unix_s: float
    physics_step: int | None = None   # simulation only: raw PhysX step index (the value session._clock() returns)

    def as_dict(self): return asdict(self)


@dataclass(frozen=True)
class EpisodeBudget:
    ticks_used: int
    ticks_allowed: int
    original_ticks_allowed: int
    scale: float
    kind: str                  # 'native_control_ticks'

    @property
    def ticks_left(self): return max(0, self.ticks_allowed - self.ticks_used)

    def as_dict(self): return {**asdict(self), 'ticks_left': self.ticks_left}


class StopCondition:
    """When the running action must stop (T2 step 5). Pure state and arithmetic; the backend asks it once per control period.

    One object lives as long as the execution channel. ``begin`` starts an action, ``end`` closes it. ``tick`` is the
    per-period check: it counts the period (only when there is a tick limit), marks the action cancelled when the tick
    limit, the wall limit or ``cancel_after_ticks`` is passed, and says whether the action is cancelled. ``cancelled``
    keeps every cancelled action id of the run (the channel reads it after the action).

    ``limits()`` returns (tick limit or None, wall limit in seconds) and is read at every check, as the channel read its
    two constants at every check. ``cancel_after_ticks`` is a host check hook (bench, mechanism check): the remaining
    periods before a forced cancel. It is not cleared by ``begin`` / ``end``; once it reaches zero every later action
    stops on its first period until the host sets it back to None. These are the rules the channel had, kept exactly."""

    def __init__(self, limits, clock=time.monotonic):
        self.cancelled = set(); self.active = None; self.cancel_after_ticks = None
        self.limits = limits; self.ticks = 0; self.started = None; self._clock = clock

    def begin(self, action_id):
        self.active = action_id; self.started = self._clock(); self.ticks = 0

    def end(self):
        self.active = None

    def request_cancel(self, action_id):
        self.cancelled.add(action_id)

    @property
    def stopped(self):
        """True when the action now running is cancelled (a new control segment of it must not start)."""
        return self.active in self.cancelled

    def wall_exceeded(self):
        return self._clock() - self.started > self.limits()[1]

    def tick(self):
        tick_limit, wall_limit_s = self.limits()
        if tick_limit is not None:
            self.ticks += 1
            if self.ticks > tick_limit or self._clock() - self.started > wall_limit_s: self.cancelled.add(self.active)
        elif self._clock() - self.started > wall_limit_s: self.cancelled.add(self.active)
        if self.cancel_after_ticks is not None:
            self.cancel_after_ticks -= 1
            if self.cancel_after_ticks <= 0: self.cancelled.add(self.active)
        return self.stopped


@dataclass(frozen=True)
class IdleToken:
    physics_step: int
    wall_s: float


@dataclass(frozen=True)
class IdleReport:
    physics_advanced: bool
    physics_steps: int
    seconds: float
    max_joint_drift_rad: float | None = None   # real robot; None in simulation (physics is paused)

    def as_dict(self): return asdict(self)


@runtime_checkable
class PolicyBackend(Protocol):
    def describe(self) -> dict: ...
    def observe(self, destination) -> tuple[dict, list]: ...
    def proprioception(self) -> dict: ...
    def joint_feedback(self) -> dict: ...
    def clock(self) -> BackendTime: ...
    def budget(self) -> EpisodeBudget: ...
    # T2 step 2: narrow reads of the two clock fields alone. Call sites that only need the step index (deltas, per-step
    # hooks) use these so nothing else (tick counter, wall clock) is read there. physics_step() is simulation-only: it is
    # the value clock().physics_step carries; a backend without a physics stepper raises CapabilityUnavailable.
    def physics_step(self) -> int: ...
    def backend_seconds(self) -> float: ...
    def run_control(self, **request) -> int: ...
    def hold(self, arms: Sequence[str], parts: str = 'arm') -> dict: ...
    def retain_arm_target(self, arm: str, joints: Sequence[float]) -> None: ...
    # T2 step 5: the control loop asks ``stop.tick()`` once per control period before the action's own arrival test,
    # and does not start a control segment while ``stop.stopped`` is true.
    def guard_control(self, stop: 'StopCondition') -> None: ...
    # T2 step 8: motion strategies register with the backend instead of replacing its executor themselves.
    def pose_strategy_installed(self) -> bool: ...
    def route_pose_targets(self, name: str, applies: Callable[..., bool], executor: Callable[..., Any]) -> None: ...
    def idle_begin(self) -> IdleToken: ...
    def idle_pump(self, token: IdleToken) -> None: ...
    def idle_end(self, token: IdleToken) -> IdleReport: ...
    def kinematics(self) -> Any: ...
    def workcell(self) -> dict: ...
    def status(self) -> Mapping[str, Any]: ...
    def abort(self, reason: str) -> None: ...
    # T2 steps 9-12. ``motion`` (attribute): motion_options.MotionOptions, what the tools hand to the executor.
    def has(self, capability: str) -> bool: ...
    def home(self, arm: str) -> Any: ...
    def record_pose_target(self, arm: str, pose: Sequence[float]) -> None: ...
    def gripper_directive(self, arm: str) -> float: ...
    def pose_list(self, target: Any) -> list: ...
    def remember_backtrack(self, before: Any, arms: Sequence[str]) -> Any: ...
    def task_instruction(self) -> str: ...
    def task_events(self) -> Any: ...
    def scene_access(self, host_bench: bool = False) -> Any: ...
    def task_source_root(self) -> Any: ...


@runtime_checkable
class KinematicsService(Protocol):
    """Robot-only kinematics and collision queries (no scene objects). Wrapped in step 10, split out in T3.
    The methods are the calls the executor and the tools actually make (design note 3.3 listed a shorter set)."""
    def joint_names(self, arm: str) -> list: ...
    def other_arm(self, arm: str) -> Any: ...
    def measured_joints(self, arm: str) -> Sequence[float]: ...
    def limits(self, arm: str) -> Any: ...
    def local_jump_limit(self) -> Any: ...
    def global_jump_limit(self) -> float: ...
    def base_origin(self, arm: str) -> Any: ...
    def fk(self, arm: str, joints: Sequence[float]) -> list: ...
    def ik_candidates(self, arm: str, current: Sequence[float], pose: Sequence[float]) -> dict: ...
    def select(self, arm: str, **request) -> dict: ...
    def solve(self, arm: str, pose: Sequence[float], **options) -> dict: ...
    def path_screen(self, arm: str, **options) -> tuple: ...
    def self_model(self, arm: str) -> Any: ...
    def inter_arm_screen(self) -> Any: ...
    def pose_error(self, a: Sequence[float], b: Sequence[float]) -> tuple: ...
    def pose_arrival(self, pose: Sequence[float]) -> Callable[..., bool]: ...
    def workspace_violation(self, pose: Sequence[float], bounds: Any) -> Any: ...


@runtime_checkable
class HostPrivate(Protocol):
    """Coordinator only. Members are filled in by later steps (scoring: 7, physics_record: 6, scene_truth: 12)."""
    def describe(self) -> dict: ...
    def subscribe_physics(self, callback: Callable[[], None], priority: int = 0) -> None: ...


def capability_table(available, reasons=None):
    """Complete table: every known capability appears, with a reason when it is not available."""
    unknown = set(available) - set(CAPABILITIES)
    if unknown: raise ValueError(f'unknown capability names: {sorted(unknown)}')
    reasons = reasons or {}
    return {name: ({'available': True} if available.get(name) else {'available': False, 'reason': reasons.get(name, 'not provided by this backend')})
            for name in CAPABILITIES}


def require(info, capability):
    """Raise CapabilityUnavailable unless describe() output ``info`` lists the capability as available."""
    entry = info.get('capabilities', {}).get(capability)
    if not entry or not entry.get('available'):
        raise CapabilityUnavailable(capability, info.get('kind', 'unknown'), (entry or {}).get('reason', 'not listed'))
    return True

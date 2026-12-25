"""Isaac Sim / RoboDojo backend behind the narrow protocol (T2 steps 1-13).

Two faces. The policy face (``session.backend``) is what the tool layer, the execution channel and the executor use:
time, budget, robot state and joint feedback (steps 2-3), holding at the measured position (4), the stop condition in
the control loop (5), the registration of a motion strategy (8), the declared motion options and the stored start state
(9), the robot-only kinematics handle (10), scripted task events (11) and the gate to the simulator's scene for the
direct-read tools (12). The host face is held by the coordinator only:
per-step physics callbacks, simulator object poses and raw camera frames for the private record (6) and the original
task scoring (7). Every method does exactly what the harness did before at its call site; nothing is re-implemented
with a different rule. ``COVERAGE`` / ``HOST_COVERAGE`` say what is here and what still waits for a later step.

The policy-face object still holds the session internally (it has to, while it forwards); what the structure guarantees
is that the host-private face is a separate object that the policy face does not reference.
"""
from contextlib import nullcontext
import json
import time
from pathlib import Path

import backend_protocol as P

#: method -> state in this step. 'forwarding' = same call as today's code path; anything else names the step that adds it.
COVERAGE = {'describe': 'forwarding', 'observe': 'forwarding', 'proprioception': 'forwarding', 'joint_feedback': 'forwarding',
            'clock': 'forwarding', 'budget': 'forwarding', 'run_control': 'forwarding_legacy_arguments (request object: step 8)',
            'guard_control': 'in_backend', 'pose_strategy_installed': 'in_backend', 'route_pose_targets': 'in_backend',
            'hold': 'forwarding', 'retain_arm_target': 'forwarding', 'idle_begin': 'forwarding', 'idle_pump': 'forwarding', 'idle_end': 'forwarding',
            'kinematics': 'forwarding (backend_isaac_kinematics.py)', 'workcell': 'forwarding', 'status': 'forwarding', 'abort': 'forwarding',
            'physics_step': 'forwarding', 'backend_seconds': 'forwarding', 'has': 'in_backend', 'home': 'forwarding',
            'record_pose_target': 'forwarding', 'gripper_directive': 'forwarding', 'pose_list': 'forwarding',
            'remember_backtrack': 'forwarding', 'task_instruction': 'forwarding', 'task_events': 'forwarding',
            'scene_access': 'in_backend (gate; truth_tools.py reads the scene)', 'task_source_root': 'in_backend'}
HOST_COVERAGE = {'scoring': 'in_backend (start_scoring; backend_isaac_scoring.py)', 'physics_record': 'in_backend (subscribe_physics, object_poses)', 'motion_camera': 'in_backend (camera_frames)',
                 'scene_truth': 'policy face: scene_access() gate (step 12)', 'task_events': 'policy face: task_events() (step 11; the end_turn tool needs it)',
                 'episode_limits': 'in_backend (set_episode_ticks, episode_limits)', 'bench': 'not_yet (host bench modes still reach into the session)',
                 'receipt_hooks': 'in_backend (set by start_scoring)'}
CAMERAS = ('head', 'left_wrist', 'right_wrist')


class IsaacRobodojoBackend:
    kind = 'isaac_robodojo'

    def __init__(self, session, mode=None):
        from motion_options import MotionOptions
        self._session, self._mode = session, mode
        self.motion = MotionOptions()      # T2 step 9: what the tools hand to the executor (was loose session attributes)
        self._kinematics = None

    # --- description -------------------------------------------------------------------------------------------------
    def _available(self):
        s = self._session; config = s.config; env = s.environment
        return {'pause_between_actions': True, 'stream_joint_targets': True, 'hold_measured': True,
                'depth_camera': config.get('depth_camera') is not False, 'effort_feedback': True, 'kinematics_local': True,
                'episode_reset': True, 'scene_truth': bool(config.get('privileged_scene_info')), 'official_scoring': True,
                'physics_record': True, 'scripted_task_events': bool(getattr(env, 'interact', False)),
                'host_bench_override': self._mode in ('calibration', 'cloth_bench'), 'emergency_stop': False}

    def has(self, capability):
        """True when this backend offers the capability in this run (the same table describe() reports)."""
        available = self._available()
        if capability not in available: raise ValueError(f'unknown capability name: {capability}')
        return bool(available[capability])

    def describe(self):
        s = self._session; config = s.config
        available = self._available()
        reasons = {'depth_camera': 'run configured without the depth camera',
                   'scene_truth': 'simulator direct read is off for this run (--privileged-scene-info not set)',
                   'scripted_task_events': 'this task has no scripted opponent',
                   'host_bench_override': 'only in calibration and cloth_bench modes',
                   'emergency_stop': 'simulation has no physical stop'}
        return {'protocol': P.PROTOCOL_VERSION, 'backend_id': 'isaac_robodojo', 'kind': self.kind,
                'embodiment': config.get('robot') or 'b601', 'task': config.get('task'), 'mode': self._mode,
                'arms': list(s.robots), 'cameras': list(CAMERAS), 'control_period_s': P.CONTROL_PERIOD_S,
                'physics_step_s': P.PHYSICS_STEP_S, 'time_model': 'paused_between_actions',
                'capabilities': P.capability_table(available, reasons), 'coverage': dict(COVERAGE),
                'note': 'T2 steps 2-13: time, budget, robot state, hold, stop condition, motion strategy, motion options, kinematics, task events and the scene gate go through this object'}

    # --- observation and state ---------------------------------------------------------------------------------------
    def observe(self, destination):
        return self._session.observe(destination)

    def proprioception(self):
        return self._session._proprioception()

    def joint_feedback(self):
        """Per arm: joint velocities and the simulator's applied-effort buffer, exactly as formal_io.publish reads them."""
        s = self._session; manager = s.environment.robot_manager; out = {}
        for arm, robot in s.robots.items():
            art = manager.robot_key[manager.robot_list.index(robot)]; state = {}
            for kind, ids in (('arm', robot.arm_joint_indices), ('gripper', robot.gripper_joint_indices)):
                state[kind + '_joint_velocity'] = art.data.joint_vel[0, ids].detach().cpu().tolist()
                state[kind + '_applied_drive_effort'] = art.data.applied_torque[0, ids].detach().cpu().tolist()
            state['additional_feedback_source'] = {'velocity': 'live simulated joint velocities; rad/s arm, m/s fingers',
                'effort': 'simulator applied actuator effort buffer; Nm arm, N fingers; not calibrated fingertip force'}
            out[arm] = state
        return out

    # --- time and budget ---------------------------------------------------------------------------------------------
    def physics_step(self):
        """Raw PhysX step index: exactly ``int(session._clock())`` (``_clock`` already returns an int) and nothing else."""
        return int(self._session._clock())

    def backend_seconds(self):
        """Simulation seconds: physics step x 0.004, the same product the harness wrote as ``session._clock()*.004``."""
        return self.physics_step() * .004

    def clock(self):
        s = self._session; step = self.physics_step()
        return P.BackendTime(ticks=int(s.environment.take_action_cnt[0]), backend_s=step * .004, kind='sim_physics',
                             wall_unix_s=time.time(), physics_step=step)

    def budget(self):
        s = self._session; env = s.environment; allowed = int(env.step_lim)
        original = int(getattr(s, 'original_native_step_limit', allowed))
        return P.EpisodeBudget(ticks_used=int(env.take_action_cnt[0]), ticks_allowed=allowed, original_ticks_allowed=original,
                               scale=float(s.config.get('native_step_limit_scale', 1.0)), kind='native_control_ticks')

    # --- control -----------------------------------------------------------------------------------------------------
    def run_control(self, **request):
        """Legacy keyword form (action_id, control, held_targets, journal, tracking, segment, reached, budget). Looked up
        on the session at call time, so the stop condition installed by guard_control stays in the path."""
        return self._session._run_native_control(**request)

    def pose_strategy_installed(self):
        """True when a pose-target strategy is already registered in this process (the stock executor is a module function,
        so there is one hook per process)."""
        from ora.environment.backends.robodojo import sparse_motion
        return bool(getattr(sparse_motion, '_rehearsal_line_installed', False))

    def route_pose_targets(self, name, applies, executor):
        """Register a motion strategy for pose-target actions (T2 step 8). For an action of this session,
        ``applies(execution, targets, interactions)`` decides whether ``executor(execution, targets, interactions, stock)``
        runs it; every other action goes to the stock executor unchanged. This is the hook line_motion.install set on the
        stock executor itself until v0.4.18. ``execution`` is still the stock executor's own object (design note A22)."""
        from ora.environment.backends.robodojo import sparse_motion
        if self.pose_strategy_installed(): raise RuntimeError('a pose-target strategy is already registered in this process')
        session = self._session; stock = sparse_motion._execute_pose_targets
        def routed(execution, targets, interactions):
            if execution.session is session and applies(execution, targets, interactions):
                return executor(execution, targets, interactions, stock)
            return stock(execution, targets, interactions)
        sparse_motion._execute_pose_targets = routed; sparse_motion._rehearsal_line_installed = True
        self._pose_strategy = name

    def guard_control(self, stop):
        """Put the execution channel's stop condition into the control loop (T2 step 5). The loop asks ``stop.tick()`` once
        per control period, before the action's own arrival test (which is then not evaluated for that period), and a
        control segment of an action that is already stopped does not start (0 periods used). This is the wrapper
        ActionChannel.__init__ installed on the session until v0.4.18, with the stop rule itself now in
        backend_protocol.StopCondition."""
        s = self._session; original = s._run_native_control
        def run_control(**kwargs):
            if stop.stopped: return 0
            arrived = kwargs['reached']
            def reached(measured):
                return stop.tick() or arrived(measured)
            return original(**{**kwargs, 'reached': reached})
        s._run_native_control = run_control

    def hold(self, arms, parts='arm'):
        """Set the drive target of each arm (or its gripper) to the measured value. Same writes as
        ActionChannel.hold_measured made before T2 step 4; a partly closed gripper keeps its measured finger positions."""
        if parts not in ('arm', 'gripper', 'both'): raise ValueError("parts must be 'arm', 'gripper' or 'both'")
        import torch
        s = self._session; m = s.environment.robot_manager; measured = s._proprioception()['end_effectors']
        for arm in arms:
            robot = s.robots[arm]; art = m.robot_key[m.robot_list.index(robot)]
            for gripper in ((False,) if parts == 'arm' else (True,) if parts == 'gripper' else (False, True)):
                if gripper:
                    values = measured[arm]['gripper_finger_qpos']; ids = robot.gripper_joint_indices
                    key = m.process_name(robot.gripper_name)
                    s.gripper_directives[arm] = float(measured[arm]['gripper'])
                else:
                    values = measured[arm]['arm_joint_qpos']; ids = robot.arm_joint_indices
                    key = m.process_name(robot.arm_name); s.pose_targets[arm] = list(measured[arm]['pose_xyz_xyzw'])
                m.control_manager.prev_control[0][key]['position'] = list(values)
                art.set_joint_position_target(torch.tensor([values], device=art.device), joint_ids=ids)
        return s._proprioception()['end_effectors']

    def retain_arm_target(self, arm, joints):
        """Remembered drive target of the arm := ``joints``; the drive itself is not commanded here (the control loop
        applies the remembered target on its next tick). The write line_motion.stream made when a stream ended early."""
        s = self._session; m = s.environment.robot_manager; key = m.process_name(s.robots[arm].arm_name)
        retained = m.control_manager.prev_control[0]
        retained[key] = {**retained[key], 'position': joints}

    # --- waiting for the model ---------------------------------------------------------------------------------------
    def idle_begin(self):
        return P.IdleToken(physics_step=int(self._session._clock()), wall_s=time.monotonic())

    def idle_pump(self, token):
        self._session.environment.render()

    def idle_end(self, token):
        steps = int(self._session._clock()) - token.physics_step
        return P.IdleReport(physics_advanced=steps != 0, physics_steps=steps, seconds=time.monotonic() - token.wall_s)

    # --- robot model and work cell -----------------------------------------------------------------------------------
    def kinematics(self):
        """Robot-only kinematics and collision queries (T2 step 10). One handle per backend."""
        if self._kinematics is None:
            from backend_isaac_kinematics import IsaacKinematics
            self._kinematics = IsaacKinematics(self._session)
        return self._kinematics

    def home(self, arm):
        """The arm's stored state at the start of the episode: {'joints', 'pose'} as the session recorded them, or None
        when it has none (T2 step 9: composites read session.home_joints / home_poses themselves until v0.4.27)."""
        s = self._session; joints = getattr(s, 'home_joints', {})
        if arm not in joints: return None
        return {'joints': joints[arm], 'pose': getattr(s, 'home_poses', {}).get(arm)}

    def record_pose_target(self, arm, pose):
        """Remembered pose target of the arm := ``pose`` (bookkeeping the stock executor keeps on the session)."""
        self._session.pose_targets[arm] = [float(v) for v in pose]

    def gripper_directive(self, arm):
        """Last commanded gripper opening of the arm (0 closed .. 1 open), as the session remembers it."""
        return float(self._session.gripper_directives[arm])

    def pose_list(self, target):
        """A pose target of the stock executor as a plain [x, y, z, qx, qy, qz, qw] list (its own conversion)."""
        from ora.environment.backends.robodojo.sparse_motion import _pose_list
        return _pose_list(target)

    def remember_backtrack(self, before, arms):
        """Tell the stock executor where these arms were before the action, for recover_pose 'previous' (its own record)."""
        from ora.environment.backends.robodojo.sparse_motion import _remember_backtrack
        return _remember_backtrack(self._session, before, arms)

    # --- task ----------------------------------------------------------------------------------------------------------
    def task_instruction(self):
        return self._session._task_instruction()

    def task_events(self):
        """Scripted events of the task (T2 step 11): the opponent of a turn-based task. On a task without one the counters
        read 0 and an empty queue, as the end_turn tool read them before."""
        return _TaskEvents(self._session.environment)

    def scene_access(self, host_bench=False):
        """The simulator's environment object, for the direct-read tools only (T2 step 12). Refused unless this run was
        started in 空间坐标开放模式 (--privileged-scene-info) or the caller is a host bench. truth_tools.py is the only
        reader; it keeps its own check (SceneTruthNotAllowed) in front of this one."""
        if not (host_bench or self._session.config.get('privileged_scene_info')):
            raise P.CapabilityUnavailable('scene_truth', self.kind, 'simulator direct read is off for this run')
        return self._session.environment

    def task_source_root(self):
        """The task definition executed by this run, including its full-information document export."""
        if hasattr(self._session,'effective_task_source_root'):
            return self._session.effective_task_source_root
        return Path(__file__).resolve().parents[3] / 'ora-runtime/robodojo-runtime/source/RoboDojo/task/RoboDojo'

    def workcell(self):
        """Table plane the executor uses. The plane line_motion.install resolved (declared constant, depth estimate, or
        the scene in a simulator-direct-read run) when present; otherwise resolved the same way."""
        s = self._session; plane = self.motion.table_plane
        if plane is None:
            import workstation
            plane = workstation.resolve(s)
        return {'table_plane': dict(plane), 'workspace_bounds_m': s.config.get('workspace_bounds_m'),
                'robot_base_offset_m': s.config.get('robot_base_offset_m')}

    # --- lifecycle ---------------------------------------------------------------------------------------------------
    def status(self):
        return self._session.status()

    @property
    def is_terminal(self):
        return self._session.is_terminal

    def abort(self, reason):
        return self._session.abort(reason)


class _TaskEvents:
    def __init__(self, environment):
        self._environment = environment

    def opponent_turns(self):
        return int(getattr(self._environment, 'query_support_times', [0])[0])

    def opponent_queue_len(self):
        return len(getattr(self._environment, 'support_arm_action', [[]])[0])


def _process_gate_dirs(path):
    """Resolve (lock_dir, readback_cache_dir) for ``run`` or ``run/'runtime'``.

    Test-container runs share node-level tmpfs locks under ``/run/user/<uid>/isaac-ipc/start-gate``
    and persistent Vulkan readbacks under ``.isaac-test-data/shared-cache/graphics-readback``.
    Paths outside ``.isaac-test-data`` (offline unit tests) fall back to ``runtime/cache``.
    """
    import os
    raw = Path(path)
    resolved = raw.resolve()
    runtime = resolved if resolved.name == 'runtime' else resolved / 'runtime'
    data_root = Path(os.environ.get('ISAAC_EXPERIMENT_DATA_ROOT')
                     or (Path(__file__).resolve().parents[3] / '.isaac-test-data')).resolve()
    if resolved.is_relative_to(data_root):
        ipc_user = Path('/run/user') / str(os.getuid())
        lock_dir = ((ipc_user / 'isaac-ipc/start-gate') if ipc_user.is_dir()
                    else (Path('/dev/shm') if Path('/dev/shm').is_dir() else Path('/tmp')) / f'ora-robodojo-{os.getuid()}/start-gate')
        lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        try: lock_dir.chmod(0o700)
        except OSError: pass
        readback_dir = (data_root / 'shared-cache/graphics-readback' if os.environ.get('ISAAC_SHARED_CACHE', '1') != '0'
                        else runtime / 'cache/graphics-readback')
        readback_dir.mkdir(parents=True, exist_ok=True)
        return lock_dir, readback_dir
    fallback_runtime = raw if raw.name == 'runtime' else raw / 'runtime'
    lock_dir = fallback_runtime / 'cache/start-gate'
    readback_dir = fallback_runtime / 'cache/graphics-readback'
    lock_dir.mkdir(parents=True, exist_ok=True)
    readback_dir.mkdir(parents=True, exist_ok=True)
    return lock_dir, readback_dir


def prepare_process(run):
    """Process-wide simulator settings that must be in place before a session is made: tmpfs start-gate locks and shared
    Vulkan readback cache for Test-container runs, with automatic ``run/'runtime/cache'`` fallback for offline unit tests."""
    from ora.environment.backends.robodojo import start_gate
    lock_dir, readback_dir = _process_gate_dirs(run)
    orig_gate = getattr(start_gate, '_orig_gate', start_gate.gate)
    orig_cached = getattr(start_gate, '_orig_cached', start_gate.cached)
    start_gate._orig_gate = orig_gate
    start_gate._orig_cached = orig_cached
    start_gate.root = lambda: lock_dir
    start_gate.gate = lambda name, slots, *, timeout_s, directory=None: orig_gate(
        name, slots, timeout_s=timeout_s, directory=lock_dir if directory in (None, readback_dir) else directory)
    start_gate.cached = lambda name, inputs, produce, *, timeout_s, directory=None: orig_cached(
        name, inputs, produce, timeout_s=timeout_s, directory=directory or readback_dir)
    return lock_dir


def synchronize_motion(session):
    """Synchronize RGB-only reads on the three native clocks and camera poses (without observe()'s bbox3D geometry gate)."""
    from ora.environment.backends.robodojo.camera_capture import physical_camera_pose, synchronize_render_products
    env = session.environment
    timeline = env.sim.sim
    cm = env.capture_manager
    saved_gate = getattr(cm, "_robot_geometry_gate", None)
    if saved_gate is not None:
        cm._robot_geometry_gate = None
    try:
        receipt = synchronize_render_products(
            manager=cm, render=env.render,
            physics_clock=lambda: int(timeline.current_time_step_index),
            simulation_time=lambda: float(timeline.current_time),
            physical_poses=lambda: [physical_camera_pose(camera, use_fabric=env.use_fabric)
                                    for camera in env.camera_manager.cameras[0]],
            output_root=env.harness_output_root,
            simulation_time_offset_s=getattr(env, "harness_simulation_time_offset_s", None),
        )
    finally:
        if saved_gate is not None:
            cm._robot_geometry_gate = saved_gate
    return {"render_calls": len(receipt["samples"]), "matched": receipt["matched"],
            "simulation_time_s": receipt["simulation_time_s"],
            "camera_times_s": [item["simulation_time_s"] for item in receipt["samples"][-1]["cameras"]]}

def initialization_steps(env, render=False):
    """Preserve native reset elapsed physics without sampling placement conditions."""
    for _ in range(300):
        env.sim_step(render=render)
    return True, []


def configure_egg_event_reset(session):
    """Install the event-only reset before normal session backend attachment."""
    env = session.environment
    env.scene_manager.layout_manager.check_layout_stability = initialization_steps
    env.reward_manager.step = lambda *args, **kwargs: None
    reader = IsaacRobodojoBackend(session)

    def budget_only():
        budget = reader.budget()
        if budget.ticks_used >= budget.ticks_allowed:
            session._fault('native_action_budget_exhausted')
    env.advance_official_terminal = budget_only


class IsaacHostPrivate:
    """Coordinator-only face: what only the host may use (per-step physics callbacks, simulator object poses, raw camera
    frames for the motion record). Never passed to TaskTools. Scoring (step 7), scene direct read (step 12) and task
    events (step 11) are still to move here."""

    def __init__(self, session, mode=None):
        self._session, self._mode = session, mode; self._physics_callbacks = []; self._labels = None

    def describe(self):
        return {'protocol': P.PROTOCOL_VERSION, 'kind': IsaacRobodojoBackend.kind, 'members': dict(HOST_COVERAGE),
                'visibility': 'host only; never passed to TaskTools'}

    def start_scoring(self):
        """Begin private scoring for this episode (T2 step 7): the original reward manager keeps running every tick, online
        reads of it are refused, and ``finish()`` on the returned object reads the original result once at the end."""
        from backend_isaac_scoring import OfflineEvaluation
        self.scoring = OfflineEvaluation(self._session)
        return self.scoring

    def set_episode_ticks(self, ticks):
        """Episode length in control ticks := ``ticks``. The session keeps its own copies of the limit (native ticks and
        physics steps); all three move together (v0.4.0 scaled only the first and episodes still ended at the old count)."""
        s = self._session; s.environment.step_lim = int(ticks)
        s.native_action_limit = int(s.environment.step_lim); s.max_sim_steps = int(s.environment.step_lim) * 10

    def episode_limits(self):
        s = self._session
        return {'applied': int(s.environment.step_lim), 'session_native_action_limit': int(s.native_action_limit),
                'session_max_sim_steps': int(s.max_sim_steps)}

    def flush_diagnostics(self):
        """Flush the robot adapter's drive diagnostics stream when it has one (B601)."""
        diagnostics = getattr(self._session, 'drive_diagnostics', None)
        if diagnostics: diagnostics.flush()

    def close_diagnostics(self):
        diagnostics = getattr(self._session, 'drive_diagnostics', None)
        if diagnostics: diagnostics.close()

    def capture_initial_task_instruments(self, run, packet):
        """Bind host-only initial geometry to the first observation; return the native button sampler."""
        from task_instruments import TASKS, ButtonTravel, bind_observation, capture_scene
        session = self._session
        task = session.config.get("task")
        if task not in TASKS:
            return None
        import omni.usd
        import private_marker
        from egg_pose_audit import _fixed_basket
        from tube_evaluation import visible_mesh
        env = session.environment
        buttons = ButtonTravel(env.scene_manager.layout_manager) if task == "press_by_number" else None
        capture_scene(run, env, task, session.backend.physics_step, omni.usd.get_context().get_stage(),
                      visible_mesh, _fixed_basket, session.robots, buttons=buttons, marker=private_marker.tag)
        bind_observation(run, round(packet["simulation_seconds"] / P.PHYSICS_STEP_S), packet["observation_id"], packet)
        return buttons

    def subscribe_physics(self, callback, priority=0):
        """Call ``callback()`` after every physics step (250 Hz), in priority order, then in subscription order (T2 step 6).
        The first subscription wraps the simulator's step function at that moment, which is where the Recorder wrapped it
        until v0.4.18: hooks installed earlier (the B601 drive diagnostics) stay inside and run before the callbacks."""
        if not self._physics_callbacks:
            environment = self._session.environment; original = environment.sim_step; callbacks = self._physics_callbacks
            def step(*args, **kwargs):
                out = original(*args, **kwargs)
                for _, _, registered in callbacks: registered()
                return out
            environment.sim_step = step
        self._physics_callbacks.append((int(priority), len(self._physics_callbacks), callback))
        self._physics_callbacks.sort(key=lambda row: row[:2])

    def object_poses(self):
        """Pose of every scene object, read from the simulator (host private: the per-step physics record and host checks).
        The label list is fixed at the first call, as before."""
        lm = self._session.environment.scene_manager.layout_manager; rows = []
        if self._labels is None:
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

    def camera_frames(self):
        """Frozen-step RGB-only readback of the three cameras for the host motion record.

        Formal policy observations keep ``observe()`` (double-frame synchronization, depth readback and
        ``_robot_geometry_gate``) untouched; fake unit-test environments without capture views fall back to ``get_obs()``.
        """
        env = self._session.environment
        cm = getattr(env, 'capture_manager', None)
        cam_mgr = getattr(env, 'camera_manager', None)
        if (not hasattr(env, 'render') or cm is None or cam_mgr is None
                or not getattr(cm, 'tiled_cameras', None) or not getattr(cam_mgr, 'camera_names', None)):
            return env.get_obs()
        capture = getattr(self._session, "rgb_capture", None)
        with capture("motion_rgb") if capture else nullcontext({}) as audit:
            before = int(self._session._clock())
            if capture:
                audit.update(synchronize_motion(self._session))
            else:
                # Alternate host fixtures without native frame clocks.
                env.render()
                audit["render_calls"] = 1
            if int(self._session._clock()) != before:
                raise RuntimeError('motion camera render advanced physics')
            buffers = getattr(cm, '_output_buffers', {})
            vision = {}
            for cam_id, camera_name in enumerate(cam_mgr.camera_names[0]):
                pre_out = buffers.get(cam_id, {}).get('rgb')
                try:
                    out, _ = cm.tiled_cameras[cam_id].get_data('rgb', out=pre_out)
                except ValueError as exc:
                    if '(0,)' not in str(exc): raise
                    env.render()
                    audit["render_calls"] += 1
                    if int(self._session._clock()) != before:
                        raise RuntimeError('motion camera render advanced physics')
                    out, _ = cm.tiled_cameras[cam_id].get_data('rgb', out=pre_out)
                arr = out.numpy() if hasattr(out, 'numpy') else (out.cpu().numpy() if hasattr(out, 'cpu') else out)
                color = arr[0][:, :, :3]
                vision[camera_name] = {'color': color, 'shape': color.shape}
            return {'vision': vision}


def attach(session, run=None, mode=None):
    """Create both faces for a started session. Sets ``session.backend`` (policy face) and returns (policy, host).
    Writes ``backend-info.json`` (host file, outside public/) when a run directory is given."""
    policy = IsaacRobodojoBackend(session, mode); host = IsaacHostPrivate(session, mode)
    session.backend = policy
    if run is not None:
        from formal_io import save
        info = {'policy_backend': policy.describe(), 'host_private': host.describe()}
        save(Path(run, 'backend-info.json'), info)
    return policy, host

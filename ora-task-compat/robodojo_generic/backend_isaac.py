"""Isaac Sim / RoboDojo backend behind the narrow protocol (T2 steps 1-8).

Two faces. The policy face (``session.backend``) is what the tool layer, the execution channel and the executor use:
time, budget, robot state and joint feedback (steps 2-3), holding at the measured position (4), the stop condition in
the control loop (5) and the registration of a motion strategy (8). The host face is held by the coordinator only:
per-step physics callbacks, simulator object poses and raw camera frames for the private record (6) and the original
task scoring (7). Every method does exactly what the harness did before at its call site; nothing is re-implemented
with a different rule. ``COVERAGE`` / ``HOST_COVERAGE`` say what is here and what still waits for a later step.

The policy-face object still holds the session internally (it has to, while it forwards); what the structure guarantees
is that the host-private face is a separate object that the policy face does not reference.
"""
import json
import time
from pathlib import Path

import backend_protocol as P

#: method -> state in this step. 'forwarding' = same call as today's code path; anything else names the step that adds it.
COVERAGE = {'describe': 'forwarding', 'observe': 'forwarding', 'proprioception': 'forwarding', 'joint_feedback': 'forwarding',
            'clock': 'forwarding', 'budget': 'forwarding', 'run_control': 'forwarding_legacy_arguments (request object: step 8)',
            'guard_control': 'in_backend', 'pose_strategy_installed': 'in_backend', 'route_pose_targets': 'in_backend',
            'hold': 'forwarding', 'retain_arm_target': 'forwarding', 'idle_begin': 'forwarding', 'idle_pump': 'forwarding', 'idle_end': 'forwarding',
            'kinematics': 'not_yet (step 10)', 'workcell': 'forwarding', 'status': 'forwarding', 'abort': 'forwarding',
            'physics_step': 'forwarding', 'backend_seconds': 'forwarding'}
HOST_COVERAGE = {'scoring': 'in_backend (start_scoring; backend_isaac_scoring.py)', 'physics_record': 'in_backend (subscribe_physics, object_poses)', 'motion_camera': 'in_backend (camera_frames)',
                 'scene_truth': 'not_yet (step 12)', 'task_events': 'not_yet (step 11)', 'bench': 'not_yet (step 2)',
                 'receipt_hooks': 'in_backend (set by start_scoring)'}
CAMERAS = ('head', 'left_wrist', 'right_wrist')


class IsaacRobodojoBackend:
    kind = 'isaac_robodojo'

    def __init__(self, session, mode=None):
        self._session, self._mode = session, mode

    # --- description -------------------------------------------------------------------------------------------------
    def describe(self):
        s = self._session; config = s.config; env = s.environment
        direct_read = bool(config.get('privileged_scene_info'))
        bench = self._mode in ('calibration', 'cloth_bench')
        available = {'pause_between_actions': True, 'stream_joint_targets': True, 'hold_measured': True,
                     'depth_camera': config.get('depth_camera') is not False, 'effort_feedback': True, 'kinematics_local': True,
                     'episode_reset': True, 'scene_truth': direct_read, 'official_scoring': True, 'physics_record': True,
                     'scripted_task_events': bool(getattr(env, 'interact', False)), 'host_bench_override': bench,
                     'emergency_stop': False}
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
                'note': 'T2 steps 2-8: reads of time, budget and robot state, hold, stop condition and motion-strategy registration go through this object'}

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
        raise NotImplementedError('kinematics handle is wrapped in T2 step 10; callers still use the ORA ik module directly')

    def workcell(self):
        """Table plane the executor uses. The plane line_motion.install resolved (declared constant, depth estimate, or
        the scene in a simulator-direct-read run) when present; otherwise resolved the same way."""
        s = self._session; plane = getattr(s, 'table_plane', None)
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
        """Raw observation of the three cameras for the motion record (the environment's own get_obs())."""
        return self._session.environment.get_obs()


def attach(session, run=None, mode=None):
    """Create both faces for a started session. Sets ``session.backend`` (policy face) and returns (policy, host).
    Writes ``backend-info.json`` (host file, outside public/) when a run directory is given."""
    policy = IsaacRobodojoBackend(session, mode); host = IsaacHostPrivate(session, mode)
    session.backend = policy
    if run is not None:
        info = {'policy_backend': policy.describe(), 'host_private': host.describe()}
        Path(run, 'backend-info.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return policy, host

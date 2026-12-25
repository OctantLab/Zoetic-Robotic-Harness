"""M12. Differential checks for M07/M09 commands, M11 sampling and M14 frames."""
from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from zoetic.sim_robodojo import (
    CAMERAS, ROBO_ROOT, SimRobodojoBackend, VideoPipeManager,
    _append_object_poses, _pack_rgb, _pose_plan,
)
from zoetic.step_io import CpuStepIO, bind_step_io


def _control_fixture(fast):
    torch = pytest.importorskip("torch")
    # This upstream file depends only on NumPy. Exercise the actual queued
    # gripper limiter without importing Kit or constructing a simulator.
    spec = spec_from_file_location("control", ROBO_ROOT / "env/robot_manager/control_manager.py")
    control = module_from_spec(spec)
    spec.loader.exec_module(control)
    robots = [NS(arm_name=side + "_arm", gripper_name=side + "_ee", type="target",
                 ee_type="gripper", arm_joint_indices=list(range(6)), gripper_joint_indices=[6, 7],
                 ee_link_name="tool", gripper_scale=[0., .05],
                 gripper_move={"mimic": ["right", 1., 0.], "sign": 1.})
              for side in ("left", "right")]

    class Art:
        body_names = ["base", "tool"]

        def __init__(self):
            self.data = NS(joint_pos=torch.tensor([[0.] * 6 + [.05, .05]]),
                           joint_vel=torch.zeros((1, 8)), applied_torque=torch.arange(8.).reshape(1, 8),
                           body_link_pose_w=torch.tensor([[[0.] * 7, [.13, 1., 2., 1., 0., 0., 0.]]]))
            self.pos, self.vel = torch.empty((1, 8)), torch.full((1, 8), 17.)
            self.buffers = set()
            self.root_physx_view = NS(get_gravity_compensation_forces=lambda: self.data.applied_torque)

        def set_joint_position_target(self, target, joint_ids):
            self.buffers.add(target.data_ptr())
            self.pos[:, joint_ids] = target

        def set_joint_velocity_target(self, target, joint_ids):
            self.buffers.add(target.data_ptr())
            self.vel[:, joint_ids] = target

        def set_joint_effort_target(self, target, joint_ids):
            assert torch.equal(target, self.data.applied_torque[:, :6])

    arts = [Art(), Art()]
    def name(key):
        return key + "_joint_state"
    rm = NS(robot_list=robots, robot_key=arts, process_name=name,
            scene=NS(env_origins=torch.tensor([[.11, .25, .5]])),
            restore_name=lambda key: key.removesuffix("_joint_state"),
            get_robot_by_gripper_name=lambda key: next(r for r in robots if r.gripper_name == key),
            get_robot_obs_name=lambda: [name(k) for r in robots for k in (r.arm_name, r.gripper_name)])
    def data(robot):
        return arts[robots.index(robot)].data
    rm.get_end_effector_real_val = lambda r, env_idx_list: {0: data(r).joint_pos[0, 6:].numpy().copy()}
    rm.get_joint = lambda r, env_idx_list: {0: data(r).joint_pos[0, :6].numpy().copy()}
    def endpose(r, env_idx_list):
        pose = data(r).body_link_pose_w[0, 1].clone()
        pose[:3] -= rm.scene.env_origins[0]
        return {0: pose.numpy()}
    rm.get_real_endpose = endpose
    cm = rm.control_manager = control.ControlManager(1, rm)
    for r in robots:
        cm.prev_control[0][name(r.arm_name)] = {"position": np.zeros(6), "velocity": [0.] * 6}
        cm.prev_control[0][name(r.gripper_name)] = {"position": [.05, .05], "velocity": [0.] * 2}
    history = []
    def step(meta_control_list):
        assert not fast
        for art, r in zip(arts, robots):
            action = meta_control_list[0].get_action(rm)
            command = action[name(r.arm_name)]
            art.pos[0, :6] = torch.tensor(command["position"], dtype=torch.float32)
            art.vel[0, :6] = torch.tensor(command["velocity"], dtype=torch.float32)
            art.pos[0, 6:] = torch.tensor(action[name(r.gripper_name)]["position"], dtype=torch.float32)
    def advance(render):
        assert render is False
        for art in arts:
            history.append((art.pos.numpy().tobytes(), art.vel.numpy().tobytes()))
            # Lag by design. Reusing the previous substep's fingers would change the next clamp.
            art.data.joint_pos = (art.pos + art.data.joint_pos) * .5
    b = object.__new__(SimRobodojoBackend)
    b._robots = dict(zip(("left", "right"), robots))
    b._env = NS(robot_manager=rm, step=step, sim_step=advance, take_action_cnt=[0],
                reward_manager=NS(step=lambda env_idx_list: history.append("reward")))
    b._cfg = NS(robot="b601", egg_events_only=False)
    b._step_io = CpuStepIO(rm, torch) if fast else None
    return b, history


def test_cpu_commands_match_every_substep_including_partial_grips_and_holds():
    slow, expected = _control_fixture(False)
    fast, actual = _control_fixture(True)
    rm = fast._env.robot_manager
    origin = rm.scene.env_origins.clone()
    pose = rm.robot_key[0].data.body_link_pose_w.clone()
    for cmd in (
        {"left_arm_joint_state": {"position": [.123456781, -.2, .3, .4, .5, .6]}},
        {"left_ee_joint_state": {"position": [0.]}, "right_ee_joint_state": {"position": [.033]}},
        {},
        {"left_arm_joint_state": {"position": [-.1] * 6, "velocity": [.02] * 6},
         "right_arm_joint_state": {"position": [.7] * 6}},
        {"right_ee_joint_state": {"position": [.05]}},
    ):
        slow._step_control_tick(cmd)
        fast._step_control_tick(cmd)
        assert expected == actual
        assert slow.read_proprio() == fast.read_proprio()
        assert rm.control_manager.robot_manager is rm
    assert len(actual) == 5 * (10 * 2 + 1)
    assert all(len(art.buffers) == 3 for art in rm.robot_key)
    assert rm.scene.env_origins.equal(origin) and rm.robot_key[0].data.body_link_pose_w.equal(pose)


def test_other_devices_and_robots_do_not_bind_or_import_simulator():
    assert bind_step_io(None, NS(robot="arx_x5", physics_device="cpu")) is None
    assert bind_step_io(None, NS(robot="b601", physics_device="cuda:0")) is None


def test_cpu_binding_requires_unmodified_dispatch_and_contiguous_single_environment(monkeypatch):
    backend, _ = _control_fixture(False)
    source = backend._env.robot_manager
    cfg = NS(robot="b601", physics_device="cpu")

    class Manager:
        def control_robot(self, meta_control_list):
            raise AssertionError("binding must not issue controls")

    class Task:
        def step(self, meta_control_list):
            self.robot_manager.control_robot(meta_control_list)

    monkeypatch.setitem(sys.modules, "env.environment.task_env", NS(TaskEnv=Task))
    monkeypatch.setitem(sys.modules, "env.robot_manager.robot_manager", NS(RobotManager=Manager))
    monkeypatch.setitem(sys.modules, "env.robot_manager.control_manager",
                        NS(ControlManager=type(source.control_manager)))
    env = Task()
    rm = env.robot_manager = Manager()
    rm.__dict__.update(vars(source))
    rm.scene.num_envs = rm.num_envs = 1
    rm.sim = NS(sim=NS(device="cpu"))
    for robot in rm.robot_list:
        robot.robot_name = "b601_rs"
        robot.robot_type = "arm"
    assert isinstance(bind_step_io(env, cfg), CpuStepIO)
    rm.scene.num_envs = 2
    assert bind_step_io(env, cfg) is None
    rm.scene.num_envs = 1
    robot.type = "support"
    assert bind_step_io(env, cfg) is None
    robot.type = "target"
    robot.gripper_joint_indices = [7, 6]
    assert bind_step_io(env, cfg) is None
    robot.gripper_joint_indices = [6, 7]
    env.step = lambda **kwargs: None
    assert bind_step_io(env, cfg) is None
    del env.step
    rm.control_robot = lambda **kwargs: None
    assert bind_step_io(env, cfg) is None


def test_failed_resolution_releases_cached_pre_step_read_and_preserves_live_queue():
    backend, _ = _control_fixture(True)
    io = backend._step_io
    robot = io.rm.robot_list[0]
    def fail(_):
        io.get_end_effector_real_val(robot, [0])
        raise ValueError("invalid command")
    with pytest.raises(ValueError, match="invalid command"):
        io.resolve(NS(pop=fail))
    assert not io._command_fingers
    cm = io.rm.control_manager
    cm.reset()
    view = io.command_manager()
    assert view.control_queue is cm.control_queue and view.prev_control is cm.prev_control
    assert cm.robot_manager is io.rm


def test_pose_plan_reads_live_poses_preserving_fluid_and_missing_columns():
    calls = []
    def read(index, *, label, inst_name):
        assert index == 0 and inst_name == label + "_id"
        calls.append(label)
        if label == "missing":
            return None, None
        return np.array([len(calls), 2., 3.]), np.arange(4.)
    lm = NS(get_instance_name=lambda i, label: label + "_id", get_instance_pose=read,
            instance_type_by_env=[{"wine_id": "fluid", "coin_id": "rigid", "stand_id": "geometry"}])
    plan = tuple(_pose_plan(lm, ["coin", "wine", "missing", "stand"], ["coin", "wine"]))
    for step in range(2):
        row = []
        quats = _append_object_poses(row, lm, plan)
        assert list(quats) == ["coin"]
        np.testing.assert_equal(quats["coin"], np.arange(4.))
        np.testing.assert_equal(row, [step * 3 + 1., 2., 3.] + [np.nan] * 6 + [step * 3 + 3., 2., 3.])
    assert calls == ["coin", "missing", "stand"] * 2


def _video():
    v = object.__new__(VideoPipeManager)
    v._procs = {cam: NS(stdin=BytesIO()) for cam, _ in CAMERAS}
    v._frame_counts = dict.fromkeys(v._procs, 0)
    v._last_rgb, v._last_capture_s = {}, {}
    v._time_ranges = {cam: [] for cam in v._procs}
    v._motion_sim_s, v._closed, v.fps = 0., False, 25
    return v


def test_video_retains_temporal_renders_and_padding_source_with_reused_camera_buffer():
    def run(skip_duplicate_end):
        b = object.__new__(SimRobodojoBackend)
        video = b._video = _video()
        b._last_vid_sim_s = -1.
        renders, reads = [], []
        buf = np.zeros((2, 2, 4), dtype=np.uint8)
        def get(i, device):
            assert device == "cpu"
            reads.append(i)
            buf[:] = [len(renders), i, 66, 255]
            return {"data": buf}
        views = [NS(camera_resolution=(2, 2), _annotators={"rgba": NS(get_data=lambda device, i=i: get(i, device))})
                 for i, _ in enumerate(CAMERAS)]
        sim = NS(current_time_step_index=0)
        b._env = NS(sim=NS(sim=sim), render=lambda: renders.append(sim.current_time_step_index),
                    camera_manager=NS(camera_names=[[src for _, src in CAMERAS]]),
                    capture_manager=NS(tiled_cameras=views))
        b._sync_wrists = lambda: None
        for ticks in (0, 3, 4, 6, 1, 0):
            b._maybe_video_frame(force=True)
            for _ in range(ticks):
                sim.current_time_step_index += 10
                b._maybe_video_frame()
            if skip_duplicate_end:
                b._finish_video_frame()
            else:
                b._maybe_video_frame(force=True)
        return (renders, video._time_ranges, video._frame_counts,
                [p.stdin.getvalue() for p in video._procs.values()]), len(reads)
    original, n = run(False)
    optimized, m = run(True)
    assert optimized == original
    assert m == n - 3 * len(CAMERAS)
    assert set(optimized[2].values()) == {14}
    assert len(set(optimized[3])) == len(CAMERAS)


def test_rgb_packing_exact_for_strided_rgba_and_caller_owned_frames():
    buf = np.arange(8 * 12 * 4, dtype=np.uint8).reshape(8, 12, 4)[::-1, ::2]
    packed = _pack_rgb(buf)
    expected = buf[..., :3].tobytes()
    assert packed.tobytes() == expected and packed.flags.c_contiguous
    buf.fill(0)
    video = _video()
    video.push_frames({"head": packed}, dt_motion_s=0.)
    packed.fill(0)
    video.push_frames({"head": packed}, dt_motion_s=.08)
    assert video._procs["head"].stdin.getvalue() == expected + packed.tobytes()

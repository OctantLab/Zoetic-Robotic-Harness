"""M09/M10. Session-local I/O for the standard single-environment CPU B601.

Keep RoboDojo's control queue, missing-target resolution and gripper limiter.
Only the read and write boundaries use the known CPU tensor layout. No import
of Isaac Lab or torch before Kit startup, and no changes to upstream classes.
"""
from __future__ import annotations

from copy import copy
from typing import Any

import numpy as np

ARM_JOINTS = slice(0, 6)
FINGER_JOINTS = slice(6, 8)


class _ArmIO:
    def __init__(self, rm, robot, art, torch):
        self.art = art
        self.arm_key = rm.process_name(robot.arm_name)
        self.finger_key = rm.process_name(robot.gripper_name)
        self.link = art.body_names.index(robot.ee_link_name)
        # Isaac Lab's target setters copy into their own buffers synchronously.
        # The NumPy views below share only this session's staging tensors.
        self.pos = torch.empty((1, 6), dtype=torch.float32, device="cpu")
        self.vel = torch.empty_like(self.pos)
        self.grip = torch.empty((1, 2), dtype=torch.float32, device="cpu")
        self._pos = self.pos.numpy()[0]
        self._vel = self.vel.numpy()[0]
        self._grip = self.grip.numpy()[0]

    def write(self, resolved):
        cmd = resolved[self.arm_key]
        self._pos[:] = cmd["position"]
        self._vel[:] = cmd["velocity"]  # MetaControl also allows scalar zero.
        self._grip[:] = resolved[self.finger_key]["position"]
        self.art.set_joint_position_target(self.pos, joint_ids=ARM_JOINTS)
        self.art.set_joint_velocity_target(self.vel, joint_ids=ARM_JOINTS)
        self.art.set_joint_position_target(self.grip, joint_ids=FINGER_JOINTS)

    def fingers(self):
        return self.art.data.joint_pos.detach().numpy()[0, FINGER_JOINTS].copy()

    def feedback(self, origin):
        pose = self.pose(origin)
        data = self.art.data
        joints = data.joint_pos.detach().numpy()[0].astype(np.float64)
        vel = data.joint_vel.detach().numpy()[0, ARM_JOINTS].astype(np.float64)
        eff = data.applied_torque.detach().numpy()[0, ARM_JOINTS].astype(np.float64)
        return pose, joints[ARM_JOINTS], joints[FINGER_JOINTS], vel, eff

    def pose(self, origin=None):
        # Read the current Isaac Lab timestamped tensor on every call. Copy
        # before subtracting the origin, in the same precision as RoboDojo.
        pose = self.art.data.body_link_pose_w.detach().numpy()[0, self.link].copy()
        if origin is not None:
            pose[:3] -= origin.detach().numpy()[0]
        return pose


class CpuStepIO:
    """One session, two target arms. Only pre-step command reads are memoized."""

    def __init__(self, rm, torch):
        self.rm = rm
        self.arms = {id(robot): _ArmIO(rm, robot, rm.robot_key[i], torch)
                     for i, robot in enumerate(rm.robot_list)}
        self._command_fingers: dict[int, dict[int, np.ndarray]] = {}
        self.get_robot_by_gripper_name = rm.get_robot_by_gripper_name
        self.restore_name = rm.restore_name
        self.get_robot_obs_name = rm.get_robot_obs_name

    def command_manager(self):
        # Share the real FIFO and prev_control list, including any reset since
        # the last tick. Only this local view uses the command read cache.
        cm = copy(self.rm.control_manager)
        cm.robot_manager = self
        return cm

    def get_end_effector_real_val(self, robot, env_idx_list=None):
        if env_idx_list != [0]:
            return self.rm.get_end_effector_real_val(robot, env_idx_list=env_idx_list)
        key = id(robot)
        if key not in self._command_fingers:
            self._command_fingers[key] = {0: self.arms[key].fingers()}
        return self._command_fingers[key]

    def resolve(self, cm):
        try:
            cmd = cm.pop([0])[0]
            return cmd.get_action(self, env_idx=0)
        finally:
            self._command_fingers.clear()

    def write(self, resolved):
        for arm in self.arms.values():
            arm.write(resolved)


def bind_step_io(env: Any, cfg: Any) -> CpuStepIO | None:
    """Fall back to env.step for other devices, layouts and task overrides."""
    if cfg.robot != "b601" or cfg.physics_device != "cpu":
        return None
    from env.environment.task_env import TaskEnv
    from env.robot_manager.control_manager import ControlManager
    from env.robot_manager.robot_manager import RobotManager
    import torch

    rm = env.robot_manager
    if (getattr(env.step, "__func__", None) is not TaskEnv.step
            or type(rm) is not RobotManager or type(rm.control_manager) is not ControlManager
            or getattr(rm.control_robot, "__func__", None) is not RobotManager.control_robot
            or rm.num_envs != 1 or rm.scene.num_envs != 1 or str(rm.sim.sim.device) != "cpu"
            or len(rm.robot_list) != 2 or rm.scene.env_origins.device.type != "cpu"):
        return None
    for i, robot in enumerate(rm.robot_list):
        if (robot.type != "target" or robot.robot_type != "arm" or robot.robot_name != "b601_rs"
                or tuple(robot.arm_joint_indices) != tuple(range(6))
                or tuple(robot.gripper_joint_indices) != (6, 7)):
            return None
        art = rm.robot_key[i]
        if (robot.ee_link_name not in art.body_names or art.data.joint_pos.shape != (1, 8)
                or art.data.joint_pos.device.type != "cpu" or art.data.body_link_pose_w.device.type != "cpu"):
            return None
    return CpuStepIO(rm, torch)

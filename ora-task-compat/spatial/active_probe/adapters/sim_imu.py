"""Simulation side of a camera IMU: the simulator gives none, so readings are synthesised from how the camera moved.

Input is the robot's own per-control-tick end-effector pose (controller/action-*.json in a run directory, a robot
reading that the harness records but does not publish to the model) times the fixed camera mount.  This file is
the stand-in for the sensor itself; the estimator only ever receives the resulting ImuSeries.
"""
import json
from pathlib import Path
import numpy as np
from se3 import pose_to_T, inv_T
import imu as imu_mod

PHYSICS_DT = 0.004


CONTROL_DT = 0.04


def action_traces(run_dir):
    """action_id -> list of per-tick samples (the robot's measured end-effector poses during that action)."""
    out = {}
    for f in sorted((Path(run_dir) / 'controller').glob('action-*.json')):
        try: d = json.loads(f.read_text())
        except Exception: continue
        if d.get('action_id'): out[d['action_id']] = d.get('samples', [])
    return out


def camera_trajectory(traces, packets, ia, ib, arm, fa, fb, mount, max_gap_m=0.03):
    """Camera poses from shot packets[ia] to shot packets[ib]: every control tick of the actions executed in between.

    Ticks are 40 ms apart; actions without a recorded trace (gripper, wait) contribute rest.  Returns
    (t seconds from the first shot, poses (N,4,4), info).  If the recorded ticks do not join the two shot poses
    (gap > max_gap_m) the trajectory is replaced by a smooth straight move and info says so.
    """
    poses = [fa.T_world_cam]; used = 0
    for p in packets[ia + 1: ib + 1]:
        aid = (p.get('action_result') or {}).get('action_id')
        for smp in traces.get(aid, []):
            m = (smp.get('measured') or {}).get(arm)
            if m and 'pose_xyz_xyzw' in m: poses.append(pose_to_T(m['pose_xyz_xyzw']) @ mount); used += 1
    poses.append(fb.T_world_cam)
    P = np.array(poses); step = np.linalg.norm(np.diff(P[:, :3, 3], axis=0), axis=1)
    info = {'ticks': used, 'max_step_m': float(step.max()), 'source': 'recorded control ticks'}
    if used < 2 or step.max() > max_gap_m:
        n = max(int(round(max(fb.t - fa.t, 1.0) / CONTROL_DT)), 10); s = (1 - np.cos(np.pi * np.linspace(0, 1, n + 1))) / 2
        from se3 import log_so3, exp_so3, make_T
        w = log_so3(fa.T_world_cam[:3, :3].T @ fb.T_world_cam[:3, :3])
        P = np.array([make_T(fa.T_world_cam[:3, :3] @ exp_so3(w * k), fa.T_world_cam[:3, 3] + k * (fb.T_world_cam[:3, 3] - fa.T_world_cam[:3, 3])) for k in s])
        info = {'ticks': used, 'max_step_m': float(step.max()), 'source': 'smooth straight move (recorded ticks missing or not joining the two shots)'}
    return np.arange(len(P)) * CONTROL_DT, P, info


def synthesize(ts, Ts, noise, rng, T_cam_imu=None):
    clean = imu_mod.trajectory_to_imu(ts, Ts, T_cam_imu)
    return imu_mod.add_noise(clean, noise, rng, T_cam_imu)

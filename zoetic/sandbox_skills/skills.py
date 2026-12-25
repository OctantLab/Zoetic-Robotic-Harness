"""Transparent helper functions mounted read-only at `/lib/skills.py` inside the policy sandbox.

Design principles:
- Standalone Python + NumPy only (zero host-only imports), readable and copy-modifiable by the policy.
- Every geometric/kinematic parameter is explicitly passed by the caller (zero hidden magic tolerances).
- Returns complete numeric receipts and measured state snapshots; never declares grasp/place 'success'.
"""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np


def _call_tool(tools: Any, name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if hasattr(tools, "invoke"):
        return tools.invoke(name, payload)
    if hasattr(tools, "call"):
        return tools.call(name, **payload)
    return getattr(tools, name)(**payload)


def _pose7(xyz: Sequence[float], quat_xyzw: Sequence[float]) -> list[float]:
    p, q = [float(v) for v in xyz], [float(v) for v in quat_xyzw]
    if len(p) != 3 or len(q) != 4:
        raise ValueError(f"Expected xyz(3) and quat_xyzw(4); got lengths {len(p)} and {len(q)}")
    return p + q


def approach_and_grasp(
    tools: Any, *, arm: str, pregrasp_xyz: Sequence[float], grasp_xyz: Sequence[float],
    orientation_xyzw: Sequence[float], open_width_m: float, close_width_m: float,
    lift_xyz: Sequence[float] | None = None, approach_speed_scale: float = 1.0,
    descend_speed_scale: float = 0.5, lift_speed_scale: float = 0.5,
    settle_ticks: int = 5, abort_on_incomplete_approach: bool = True,
) -> dict[str, Any]:
    """Open gripper, move on straight lines to pregrasp and grasp, close jaws, optionally settle and lift."""
    receipts: list[dict[str, Any]] = [_call_tool(tools, "gripper", {"arm": arm, "width_m": float(open_width_m)})]
    stopped_stage: str | None = None

    r_pre = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(pregrasp_xyz, orientation_xyzw), "speed_scale": float(approach_speed_scale), "open_jaws": True})
    receipts.append(r_pre)
    if abort_on_incomplete_approach and r_pre.get("stop_reason") != "completed_trajectory":
        return {"arm": arm, "stopped_stage": "pregrasp", "receipts": receipts, "post_state": _call_tool(tools, "robot_state", {})}

    r_desc = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(grasp_xyz, orientation_xyzw), "speed_scale": float(descend_speed_scale), "open_jaws": True})
    receipts.append(r_desc)
    if abort_on_incomplete_approach and r_desc.get("stop_reason") not in ("completed_trajectory", "fingers_stopped_before_target", "stalled"):
        return {"arm": arm, "stopped_stage": "descend", "receipts": receipts, "post_state": _call_tool(tools, "robot_state", {})}

    receipts.append(_call_tool(tools, "gripper", {"arm": arm, "width_m": float(close_width_m)}))
    if int(settle_ticks) > 0:
        receipts.append(_call_tool(tools, "wait_ticks", {"ticks": int(settle_ticks)}))

    at_bottom_state = _call_tool(tools, "robot_state", {})
    bottom_arm = (at_bottom_state.get("end_effectors") or {}).get(arm) or {}
    post_lift_state: dict[str, Any] | None = None
    lift_z_delta_m: float | None = None

    if lift_xyz is not None:
        r_lift = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(lift_xyz, orientation_xyzw), "speed_scale": float(lift_speed_scale), "open_jaws": False})
        receipts.append(r_lift)
        if r_lift.get("stop_reason") != "completed_trajectory":
            stopped_stage = "lift"
        post_lift_state = _call_tool(tools, "robot_state", {})
        top_arm = (post_lift_state.get("end_effectors") or {}).get(arm) or {}
        if bottom_arm.get("pose_xyz_xyzw") and top_arm.get("pose_xyz_xyzw"):
            lift_z_delta_m = float(top_arm["pose_xyz_xyzw"][2] - bottom_arm["pose_xyz_xyzw"][2])

    final_arm = ((post_lift_state or at_bottom_state).get("end_effectors") or {}).get(arm) or {}
    return {
        "arm": arm, "stopped_stage": stopped_stage, "receipts": receipts,
        "bottom_finger_gap_m": bottom_arm.get("finger_gap_m"),
        "bottom_finger_excess_m": bottom_arm.get("finger_excess_over_target_m"),
        "final_finger_gap_m": final_arm.get("finger_gap_m"),
        "final_finger_excess_m": final_arm.get("finger_excess_over_target_m"),
        "lift_z_delta_m": lift_z_delta_m, "at_bottom_state": at_bottom_state, "post_lift_state": post_lift_state,
    }


def linear_carry(
    tools: Any, *, arm: str, waypoints_xyz: Sequence[Sequence[float]],
    orientation_xyzw: Sequence[float], speed_scale: float = 0.7, abort_on_incomplete_segment: bool = True,
) -> dict[str, Any]:
    """Carry along an explicit list of straight-line 3D waypoints, recording finger gap before and after."""
    pts = [[float(c) for c in wp] for wp in waypoints_xyz]
    if not pts:
        raise ValueError("waypoints_xyz must contain at least one 3D waypoint")
    init_arm = ((_call_tool(tools, "robot_state", {}).get("end_effectors") or {}).get(arm)) or {}
    receipts: list[dict[str, Any]] = []
    stopped_segment: int | None = None

    for idx, wp in enumerate(pts):
        rcpt = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(wp, orientation_xyzw), "speed_scale": float(speed_scale), "open_jaws": False})
        receipts.append(rcpt)
        if abort_on_incomplete_segment and rcpt.get("stop_reason") != "completed_trajectory":
            stopped_segment = idx
            break

    fin_arm = ((_call_tool(tools, "robot_state", {}).get("end_effectors") or {}).get(arm)) or {}
    g0, g1 = init_arm.get("finger_gap_m"), fin_arm.get("finger_gap_m")
    return {
        "arm": arm, "segments_requested": len(pts), "segments_executed": len(receipts),
        "stopped_at_segment": stopped_segment, "receipts": receipts,
        "initial_finger_gap_m": g0, "final_finger_gap_m": g1,
        "finger_gap_delta_m": None if (g0 is None or g1 is None) else float(g1 - g0),
        "final_pose_xyz_xyzw": fin_arm.get("pose_xyz_xyzw"),
    }


def gentle_place(
    tools: Any, *, arm: str, preplace_xyz: Sequence[float], place_xyz: Sequence[float],
    retreat_xyz: Sequence[float], orientation_xyzw: Sequence[float], release_width_m: float,
    approach_speed_scale: float = 0.7, descend_speed_scale: float = 0.35,
    retreat_speed_scale: float = 0.5, settle_ticks: int = 5, abort_on_incomplete_preplace: bool = True,
) -> dict[str, Any]:
    """Move to preplace, descend to place, open gripper to release_width_m, settle, and retreat."""
    r_pre = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(preplace_xyz, orientation_xyzw), "speed_scale": float(approach_speed_scale), "open_jaws": False})
    receipts: list[dict[str, Any]] = [r_pre]
    if abort_on_incomplete_preplace and r_pre.get("stop_reason") != "completed_trajectory":
        return {"arm": arm, "stopped_stage": "preplace", "receipts": receipts, "final_state": _call_tool(tools, "robot_state", {})}

    r_place = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(place_xyz, orientation_xyzw), "speed_scale": float(descend_speed_scale), "open_jaws": False})
    r_rel = _call_tool(tools, "gripper", {"arm": arm, "width_m": float(release_width_m)})
    receipts.extend([r_place, r_rel])
    if int(settle_ticks) > 0:
        receipts.append(_call_tool(tools, "wait_ticks", {"ticks": int(settle_ticks)}))

    r_ret = _call_tool(tools, "move_line", {"arm": arm, "pose_xyz_xyzw": _pose7(retreat_xyz, orientation_xyzw), "speed_scale": float(retreat_speed_scale), "open_jaws": True})
    receipts.append(r_ret)
    return {
        "arm": arm, "stopped_stage": None if r_ret.get("stop_reason") == "completed_trajectory" else "retreat",
        "place_stop_reason": r_place.get("stop_reason"),
        "place_measured_pose_xyz_xyzw": r_place.get("measured_pose_xyz_xyzw"),
        "release_finger_gap_m": r_rel.get("finger_gap_m"),
        "retreat_measured_pose_xyz_xyzw": r_ret.get("measured_pose_xyz_xyzw"),
        "receipts": receipts, "final_state": _call_tool(tools, "robot_state", {}),
    }


def triangulate_rays(ray_origins_world: Sequence[Sequence[float]], ray_dirs_world: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Least-squares 3D intersection of N >= 2 calibrated RGB rays (pure geometry, no depth required)."""
    origins = np.asarray(ray_origins_world, dtype=np.float64).reshape(-1, 3)
    dirs = np.asarray(ray_dirs_world, dtype=np.float64).reshape(-1, 3)
    if origins.shape[0] < 2 or origins.shape[0] != dirs.shape[0]:
        raise ValueError("triangulate_rays requires at least 2 matching (origin, direction) rays")
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    if np.any(norms < 1e-9):
        raise ValueError("Ray directions must be non-zero")
    u_dirs = dirs / norms

    eye3, a_mat, b_vec = np.eye(3, dtype=np.float64), np.zeros((3, 3), dtype=np.float64), np.zeros(3, dtype=np.float64)
    for orig, d in zip(origins, u_dirs):
        proj = eye3 - np.outer(d, d)
        a_mat += proj
        b_vec += proj @ orig

    min_eig = float(np.linalg.eigvalsh(a_mat)[0])
    if min_eig < 1e-7:
        return {"solvable": False, "reason": "nearly_parallel_rays", "min_parallax_eigenvalue": min_eig, "point_world_m": None}

    pt = np.linalg.solve(a_mat, b_vec)
    diffs = pt[None, :] - origins
    along = np.sum(diffs * u_dirs, axis=1)
    misses = np.linalg.norm(diffs - along[:, None] * u_dirs, axis=1)
    return {
        "solvable": True, "point_world_m": [float(v) for v in pt],
        "along_ray_depths_m": [float(v) for v in along], "per_ray_miss_m": [float(v) for v in misses],
        "max_ray_miss_m": float(misses.max()), "rms_ray_miss_m": float(np.sqrt(np.mean(misses * misses))),
        "min_parallax_eigenvalue": min_eig,
    }

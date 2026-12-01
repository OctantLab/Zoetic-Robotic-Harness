"""M04 lazy observation publisher and M05 pure-numeric atomic tool layer for Zoetic v2.

Implements Option B strictly:
- Zero host blackbox composite tools (no grasp_and_verify, carry_to, place_and_release).
- Zero hidden threshold verdicts ('within 10mm', 'enough', etc.) and zero round-cutting interrupt flags.
- Lazy observation publishing: physical actions only mark `_obs_dirty = True` and record `ActionReceipt` in RunDB.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import io
import json
import math
import os
from pathlib import Path
import selectors
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Mapping
import uuid

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from zoetic.kinematics import RobotKinematics, estimate_table_plane_from_depth
from zoetic.protocol import DECLARED_TABLE_TOP_Z_M, ActionReceipt, RobotBackend, RunConfig, SimInspector
from zoetic.sandbox import public_sandbox
from zoetic.storage import RunDB, write_atomic, write_json_atomic

MAX_PYTHON_TOOL_CALLS = 80
_CAMERA_ALIASES = {
    "head": ("head", "top", "cam_head"), "top": ("top", "head", "cam_head"),
    "left_wrist": ("left_wrist", "cam_left_wrist", "left"), "right_wrist": ("right_wrist", "cam_right_wrist", "right"),
}
_LOCAL_AXIS_MAP = {
    "approach": [1.0, 0.0, 0.0], "wrist": [1.0, 0.0, 0.0], "roll": [1.0, 0.0, 0.0],
    "jaw": [0.0, 1.0, 0.0], "pitch": [0.0, 1.0, 0.0], "normal": [0.0, 0.0, 1.0], "yaw": [0.0, 0.0, 1.0],
}

_CHILD_RUNNER = r"""
import json, os, resource, socket, struct, sys, traceback

for lim, val in (
    (resource.RLIMIT_CPU, (int(sys.argv[3]), int(sys.argv[3]) + 2)),
    (resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024)),
    (resource.RLIMIT_AS, (4 * 1024 * 1024 * 1024, 4 * 1024 * 1024 * 1024)),
):
    try: resource.setrlimit(lim, val)
    except Exception: pass

def _send(sock, obj):
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">I", len(raw)) + raw)

def _recv(sock):
    hdr = bytearray()
    while len(hdr) < 4:
        c = sock.recv(4 - len(hdr))
        if not c: raise EOFError("parent closed RPC socket")
        hdr.extend(c)
    (n,) = struct.unpack(">I", bytes(hdr))
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(min(65536, n - len(buf)))
        if not c: raise EOFError("truncated RPC payload")
        buf.extend(c)
    return json.loads(buf.decode("utf-8"))

class _ToolProxy:
    def __init__(self, sock, allowed):
        self._sock, self._allowed = sock, set(allowed)
    def call(self, name, **kwargs):
        if name not in self._allowed: raise ValueError(f"Tool {name!r} is unavailable in run_python")
        _send(self._sock, {"op": "call", "name": name, "args": kwargs})
        rep = _recv(self._sock)
        if not rep.get("ok"): raise RuntimeError(rep.get("error") or f"Tool {name} failed")
        return rep.get("result")
    def __getattr__(self, name):
        if name.startswith("_") or name not in self._allowed: raise AttributeError(name)
        return lambda args_dict=None, **kw: self.call(name, **{**(args_dict or {}), **kw})

fd, skills_dir = int(sys.argv[1]), sys.argv[2]
if skills_dir and skills_dir not in sys.path: sys.path.insert(0, skills_dir)
sock = socket.fromfd(fd, socket.AF_UNIX, socket.SOCK_STREAM)
os.close(fd)
init = _recv(sock)
proxy = _ToolProxy(sock, init["allowed_tools"])
ns = {"__name__": "__main__", "tools": proxy, **{t: getattr(proxy, t) for t in init["allowed_tools"]}}
try:
    exec(compile(init["code"], "<run_python>", "exec"), ns, ns)
    res = ns.get("RESULT", None)
    try: json.dumps(res)
    except TypeError: res = repr(res)
    _send(sock, {"op": "done", "ok": True, "result": res})
except BaseException as exc:
    _send(sock, {"op": "done", "ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
finally:
    sys.stdout.flush(); sys.stderr.flush(); sock.close()
"""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], int | None], dict[str, Any]]
    requires: tuple[str, ...] = ()
    atomic_for_python: bool = True


def _encode_jpeg75(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _encode_depth_npz(depth: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, depth=np.asarray(depth, dtype=np.float32))
    return buf.getvalue()


class ToolBox:
    """Declarative pure-numeric atomic tool registry and lazy observation publisher."""

    def __init__(
        self, cfg: RunConfig, run_dir: Path, db: RunDB, backend: RobotBackend, kin: RobotKinematics,
        *, inspector: SimInspector | None = None,
    ) -> None:
        self.cfg, self.run_dir, self.db = cfg, Path(run_dir), db
        self.backend, self.kin, self.inspector = backend, kin, inspector
        self._obs_seq, self._obs_dirty = 0, True
        self._last_obs: dict[str, Any] | None = None
        self._latest_cameras: dict[str, dict[str, Any]] = {}
        self._estimated_table_z: float | None = None
        self._finish_declared = False
        self.finish_payload: dict[str, Any] | None = None
        self._action_seq = 0
        self._last_finger_targets: dict[str, float] = {}
        self._specs = self._build_specs()

    def _active_specs(self) -> dict[str, ToolSpec]:
        caps = set(self.backend.capabilities())
        if not self.cfg.depth_enabled:
            caps.discard("depth_camera")
        return {n: s for n, s in self._specs.items() if all(r in caps for r in s.requires)}

    def definitions(self) -> list[dict[str, Any]]:
        return [{"name": s.name, "description": s.description, "parameters": s.parameters} for s in self._active_specs().values()]

    def finish_declared(self) -> bool:
        return self._finish_declared

    def _active_table_z(self) -> float | None:
        if self.cfg.table_plane_mode == "depth_estimate" and self._estimated_table_z is not None:
            return self._estimated_table_z
        return DECLARED_TABLE_TOP_Z_M

    def _next_action_id(self, tool: str) -> str:
        self._action_seq += 1
        return f"act-{self._action_seq:04d}-{tool}-{uuid.uuid4().hex[:6]}"

    def ensure_fresh_observation(self) -> dict[str, Any]:
        return self.publish_observation(reason="round_boundary") if (self._obs_dirty or self._last_obs is None) else self._last_obs

    def publish_observation(self, reason: str = "manual") -> dict[str, Any]:
        self._obs_seq += 1
        obs_id = f"obs-{self._obs_seq:04d}"
        obs_root = self.run_dir / "public/observations" / obs_id
        obs_root.mkdir(parents=True, exist_ok=True)

        raw = self.backend.capture_rgbd(include_depth=self.cfg.depth_enabled) or {}
        raw_cams = raw.get("cameras") if isinstance(raw.get("cameras"), Mapping) else raw
        proprio = self._enrich_proprio(self.backend.read_proprio() or {})
        clock = self.backend.clock() or {}

        cam_records, mem_cams, image_paths, top_written = {}, {}, [], False
        for cname, cdata in raw_cams.items():
            if not isinstance(cdata, Mapping) or "rgb" not in cdata:
                continue
            rgb_arr = np.asarray(cdata["rgb"], dtype=np.uint8)
            h, w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
            intrinsic = np.asarray(cdata.get("intrinsic_3x3", cdata.get("intrinsics", np.eye(3))), dtype=np.float64).reshape(3, 3)
            cam2world = np.asarray(cdata.get("cam2world_4x4", cdata.get("extrinsics_cam2world", np.eye(4))), dtype=np.float64).reshape(4, 4)

            cdir = obs_root / cname
            cdir.mkdir(parents=True, exist_ok=True)
            jpg_bytes = _encode_jpeg75(rgb_arr)
            rgb_file = write_atomic(cdir / "rgb.jpg", jpg_bytes)
            if cname in ("head", "top") or not top_written:
                write_atomic(obs_root / "top_rgb.jpg", jpg_bytes)
                top_written = True
            image_paths.append("/" + rgb_file.relative_to(self.run_dir).as_posix())
            write_json_atomic(cdir / "calibration.json", {"camera": cname, "width": w, "height": h, "intrinsic_3x3": intrinsic.tolist(), "cam2world_4x4": cam2world.tolist()})

            depth_rel, depth_arr = None, None
            if self.cfg.depth_enabled and cdata.get("depth_m", cdata.get("depth")) is not None:
                depth_arr = np.asarray(cdata.get("depth_m", cdata.get("depth")), dtype=np.float32)
                write_atomic(cdir / "depth.npz", _encode_depth_npz(depth_arr))
                depth_rel = f"/public/observations/{obs_id}/{cname}/depth.npz"

            cam_records[cname] = {
                "rgb_path": f"/public/observations/{obs_id}/{cname}/rgb.jpg",
                "calibration_path": f"/public/observations/{obs_id}/{cname}/calibration.json",
                "depth_path": depth_rel, "width": w, "height": h,
                "intrinsic_3x3": intrinsic.tolist(), "cam2world_4x4": cam2world.tolist(),
            }
            mem_cams[cname] = {"width": w, "height": h, "intrinsic": intrinsic, "cam2world": cam2world, "depth_m": depth_arr}

        table_info: dict[str, Any] = {"mode": self.cfg.table_plane_mode, "table_top_z_m": DECLARED_TABLE_TOP_Z_M, "source": "declared calibration constant"}
        if self.cfg.table_plane_mode == "depth_estimate" and self.cfg.depth_enabled:
            table_info = {"mode": "depth_estimate", "table_top_z_m": None, "source": "depth observation unavailable"}
            hkey = next((k for k in ("head", "top") if k in mem_cams and mem_cams[k]["depth_m"] is not None), None)
            if hkey is not None:
                est = estimate_table_plane_from_depth(mem_cams[hkey]["depth_m"], mem_cams[hkey]["intrinsic"], mem_cams[hkey]["cam2world"], expected_z=DECLARED_TABLE_TOP_Z_M)
                if est.get("table_top_z_m") is not None:
                    self._estimated_table_z = float(est["table_top_z_m"])
                table_info = {**est, "source": "current depth observation"}

        packet = {
            "obs_id": obs_id, "sequence": self._obs_seq, "reason": reason, "clock": clock,
            "depth_enabled": self.cfg.depth_enabled, "table_plane": table_info,
            "cameras": cam_records, "image_paths": image_paths, "proprioception": proprio,
        }
        write_json_atomic(obs_root / "packet.json", packet)
        if self._obs_seq == 1 and (self.run_dir / "private-task-instruments/scene.json").is_file():
            from .task_instruments import bind_observation
            bind_observation(self.run_dir, clock.get("physics_step"), obs_id, packet)
        write_json_atomic(
            self.run_dir / "public/observations/latest.json",
            {
                "obs_id": obs_id,
                "sequence": self._obs_seq,
                "obs_dir": f"/public/observations/{obs_id}",
                "packet_path": f"/public/observations/{obs_id}/packet.json",
            },
        )
        self._latest_cameras, self._last_obs, self._obs_dirty = mem_cams, packet, False
        return packet

    def _resolve_camera(self, name: str) -> tuple[str, dict[str, Any]]:
        if not self._latest_cameras:
            self.ensure_fresh_observation()
        for cand in (name, *_CAMERA_ALIASES.get(name, ())):
            if cand in self._latest_cameras:
                return cand, self._latest_cameras[cand]
        raise ValueError(f"Unknown camera {name!r}; available cameras: {sorted(self._latest_cameras)}")

    def _enrich_proprio(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        ee_in = raw.get("end_effectors") if isinstance(raw.get("end_effectors"), Mapping) else {}
        default_q = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0] if self.cfg.robot == "b601" else [0.0] * self.kin.dof
        arms_out: dict[str, Any] = {}
        from_sim_link_pose = False
        for arm in ("left", "right"):
            src = dict(ee_in.get(arm) or raw.get(arm) or {})
            q = [float(v) for v in src.get("joints_rad", src.get("arm_joint_qpos", default_q))[: self.kin.dof]]
            raw_pose = src.get("pose_xyz_xyzw")
            if raw_pose is not None:
                pose = [float(v) for v in raw_pose]
                from_sim_link_pose = True
            else:
                pose = [float(v) for v in self.kin.fk(arm, q)["pose_xyz_xyzw"]]
            fingers = [float(v) for v in src.get("finger_positions_m", src.get("gripper_qpos", [0.05, 0.05]))]
            fgap = float(src["finger_gap_m"]) if src.get("finger_gap_m") is not None else float(sum(fingers))
            ftgt = src.get("finger_target_sum_m", self._last_finger_targets.get(arm))
            ftgt_f = None if ftgt is None else float(ftgt)
            fexc = float(src["finger_excess_over_target_m"]) if src.get("finger_excess_over_target_m") is not None else (None if ftgt_f is None else float(fgap - ftgt_f))
            arms_out[arm] = {
                "joints_rad": q,
                "joint_velocities_rad_s": [float(v) for v in src.get("joint_velocities_rad_s", [0.0] * self.kin.dof)],
                "joint_efforts_nm": [float(v) for v in src.get("joint_efforts_nm", [0.0] * self.kin.dof)],
                "pose_xyz_xyzw": pose, "finger_positions_m": fingers, "finger_gap_m": round(fgap, 6),
                "finger_target_sum_m": None if ftgt_f is None else round(ftgt_f, 6),
                "finger_excess_over_target_m": None if fexc is None else round(fexc, 6),
            }
        clr = self.kin.clearance(arms_out["left"]["joints_rad"], arms_out["right"]["joints_rad"], table_top_z_m=self._active_table_z())
        extra = {k: v for k, v in raw.items() if k not in ("end_effectors", "left", "right", "measurement_source")}
        meas_source = str(
            raw.get("measurement_source")
            or ("simulator_link_pose_and_joint_encoders" if from_sim_link_pose else "robot_joint_encoders_and_urdf_fk")
        )
        return {
            **extra, "end_effectors": arms_out,
            "clearance": {**clr, "left_pair": list(clr["left_pair"]), "right_pair": list(clr["right_pair"]), "inter_pair": list(clr["inter_pair"])},
            "measurement_source": meas_source,
        }

    def _record_physical_receipt(self, receipt: ActionReceipt, round_idx: int | None) -> dict[str, Any]:
        self._obs_dirty = True
        d = receipt.as_dict()
        self.db.record_action(round_idx, d)
        return d

    def _extract_pose_arg(self, args: Mapping[str, Any], current_pose: list[float]) -> tuple[list[float], list[float]]:
        pose = args.get("pose_xyz_xyzw") or args.get("target_pose_xyz_xyzw")
        if pose is not None:
            p = [float(v) for v in pose]
            if len(p) != 7:
                raise ValueError(f"pose_xyz_xyzw must have 7 elements, got {len(p)}")
            return p[:3], p[3:7]
        xyz = args.get("target_xyz") or args.get("xyz") or args.get("position_m")
        if xyz is None:
            raise ValueError("Missing target pose: provide pose_xyz_xyzw or target_xyz")
        quat = args.get("target_quat_xyzw") or args.get("orientation_xyzw") or current_pose[3:7]
        return [float(v) for v in xyz], [float(v) for v in quat]

    def _tool_observe(self, args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        return self.publish_observation(reason=str(args.get("reason") or "policy_observe"))

    def _tool_robot_state(self, _args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        return {"clock": self.backend.clock(), "budget": self.backend.budget(), **self._enrich_proprio(self.backend.read_proprio() or {})}

    def _tool_move_line(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        arm = str(args["arm"])
        proprio = self._enrich_proprio(self.backend.read_proprio() or {})
        state = proprio["end_effectors"]
        if arm not in state:
            raise ValueError(f"Invalid arm {arm!r}; expected 'left' or 'right'")
        other = "right" if arm == "left" else "left"
        start_q, other_q, cur_pose = state[arm]["joints_rad"], state[other]["joints_rad"], state[arm]["pose_xyz_xyzw"]
        tgt_xyz, tgt_quat = self._extract_pose_arg(args, cur_pose)
        open_jaws = bool(args["open_jaws"]) if "open_jaws" in args else (state[arm]["finger_gap_m"] >= 0.04)

        plan = self.kin.plan_line(
            arm, start_q, other_q, tgt_xyz, tgt_quat, current_pose_xyz_xyzw=cur_pose,
            speed_scale=float(args.get("speed_scale", 1.0)),
            elbow_min_m=self.cfg.elbow_clearance_min_m, inter_arm_min_m=self.cfg.inter_arm_clearance_min_m,
            table_top_z_m=self._active_table_z(), open_jaws=open_jaws,
        )
        used_pose = plan["target_pose_xyz_xyzw"]
        if len(plan["waypoints_q"]) <= 1 and plan["stop_reason"] != "completed_trajectory":
            step = int((self.backend.clock() or {}).get("physics_step", 0))
            pos_err = float(np.linalg.norm(np.asarray(tgt_xyz) - np.asarray(cur_pose[:3])))
            ori_err = float(np.linalg.norm((Rotation.from_quat(used_pose[3:]) * Rotation.from_quat(cur_pose[3:]).inv()).as_rotvec()))
            rcpt = ActionReceipt(
                action_id=self._next_action_id("move_line"), tool="move_line", arm=arm, stop_reason=plan["stop_reason"],
                planned_path_kind="cartesian_line", ticks_executed=0, sim_seconds=0.0, physics_step_start=step, physics_step_end=step,
                position_error_m=pos_err, max_line_deviation_m=0.0, orientation_error_rad=ori_err,
                finger_gap_m=state[arm]["finger_gap_m"], finger_target_sum_m=state[arm]["finger_target_sum_m"],
                finger_excess_over_target_m=state[arm]["finger_excess_over_target_m"],
                min_self_clearance_m=plan["min_self_clearance_m"], closest_link_pair=tuple(plan["closest_link_pair"]),
                min_inter_arm_clearance_m=plan["min_inter_arm_clearance_m"], measured_pose_xyz_xyzw=cur_pose,
                measured_joints_rad=start_q, measurement_source=proprio["measurement_source"],
                detail=f"planned_fraction={plan['planned_fraction']:.4f}; jaw_flipped_180={plan['jaw_flipped_180']}",
            )
            return self._record_physical_receipt(rcpt, round_idx)

        rcpt = self.backend.stream_joint_path(
            arm, plan["waypoints_q"], planned_path_kind="cartesian_line", target_pose_xyz_xyzw=used_pose,
            line_start_xyz=cur_pose[:3], line_end_xyz=tgt_xyz, min_self_clearance_m=plan["min_self_clearance_m"],
            closest_link_pair=tuple(plan["closest_link_pair"]), min_inter_arm_clearance_m=plan["min_inter_arm_clearance_m"],
            max_ticks=int(args.get("max_ticks", 500)),
        )
        stop = plan["stop_reason"] if (plan["planned_fraction"] < 1.0 - 1e-6 and rcpt.stop_reason == "completed_trajectory") else rcpt.stop_reason
        return self._record_physical_receipt(replace(rcpt, tool="move_line", stop_reason=stop, detail=(rcpt.detail + f" planned_fraction={plan['planned_fraction']:.4f}").strip()), round_idx)

    def _tool_move_joints(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        arm = str(args["arm"])
        state = self._enrich_proprio(self.backend.read_proprio() or {})["end_effectors"]
        if arm not in state:
            raise ValueError(f"Invalid arm {arm!r}")
        other = "right" if arm == "left" else "left"
        q_start, q_other = np.asarray(state[arm]["joints_rad"]), np.asarray(state[other]["joints_rad"])
        q_tgt = np.asarray(args["target_joints_rad"], dtype=np.float64).reshape(self.kin.dof)
        lo, hi = self.kin.joint_limits[:, 0], self.kin.joint_limits[:, 1]
        if np.any(q_tgt < lo - 1e-4) or np.any(q_tgt > hi + 1e-4):
            raise ValueError(f"target_joints_rad exceeds URDF joint limits for {arm}")
        q_tgt = np.clip(q_tgt, lo, hi)

        dq = q_tgt - q_start
        steps = max(1, int(math.ceil(float(np.max(np.abs(dq))) / (0.05 * max(0.05, min(2.0, float(args.get("speed_scale", 1.0))))))))
        waypoints, min_self, min_inter, closest_pair, guard_stop = [q_start.tolist()], float("inf"), float("inf"), ("none", "none"), None
        for s in range(1, steps + 1):
            qs = q_start + dq * (s / steps)
            c = self.kin.clearance(qs, q_other, table_top_z_m=self._active_table_z()) if arm == "left" else self.kin.clearance(q_other, qs, table_top_z_m=self._active_table_z())
            sv, sp, iv = float(c["left_self_m"] if arm == "left" else c["right_self_m"]), c["left_pair"] if arm == "left" else c["right_pair"], float(c["inter_arm_m"])
            if sv < min_self:
                min_self, closest_pair = sv, sp
            min_inter = min(min_inter, iv)
            if sv < self.cfg.elbow_clearance_min_m or iv < self.cfg.inter_arm_clearance_min_m or (c["min_table_clearance_m"] is not None and float(c["min_table_clearance_m"]) < 0.0):
                guard_stop = "self_clearance_guard" if sv < self.cfg.elbow_clearance_min_m else ("inter_arm_guard" if iv < self.cfg.inter_arm_clearance_min_m else "workspace_bounds")
                break
            waypoints.append(qs.tolist())

        rcpt = self.backend.stream_joint_path(
            arm, waypoints, planned_path_kind="joint_interpolation", target_pose_xyz_xyzw=self.kin.fk(arm, q_tgt)["pose_xyz_xyzw"],
            min_self_clearance_m=min_self if math.isfinite(min_self) else None, closest_link_pair=closest_pair,
            min_inter_arm_clearance_m=min_inter if math.isfinite(min_inter) else None, max_ticks=int(args.get("max_ticks", 500)),
        )
        if guard_stop and rcpt.stop_reason == "completed_trajectory":
            rcpt = replace(rcpt, stop_reason=guard_stop)  # type: ignore[arg-type]
        return self._record_physical_receipt(replace(rcpt, tool="move_joints"), round_idx)

    def _tool_rotate_ee(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        arm, angle_deg, frame = str(args["arm"]), float(args["angle_deg"]), str(args.get("frame", "local"))
        raw_axis = args.get("axis", "approach")
        axis_vec = np.asarray(_LOCAL_AXIS_MAP[raw_axis] if isinstance(raw_axis, str) else raw_axis, dtype=np.float64).reshape(3)
        axis_vec /= float(np.linalg.norm(axis_vec))

        state = self._enrich_proprio(self.backend.read_proprio() or {})["end_effectors"]
        other = "right" if arm == "left" else "left"
        q_cur, other_q = list(state[arm]["joints_rad"]), list(state[other]["joints_rad"])
        pos_xyz, r_step = list(state[arm]["pose_xyz_xyzw"][:3]), Rotation.from_quat(state[arm]["pose_xyz_xyzw"][3:])

        n_segs = max(1, int(math.ceil(abs(angle_deg) / 120.0))) if abs(angle_deg) > 179.0 else 1
        seg_rad = math.radians(angle_deg / n_segs)
        all_wps, min_self, min_inter, closest_pair, stop_reason = [q_cur], float("inf"), float("inf"), ("none", "none"), "completed_trajectory"

        for _ in range(n_segs):
            prev_r = r_step
            dr = Rotation.from_rotvec(axis_vec * seg_rad)
            r_step = (r_step * dr) if frame == "local" else (dr * r_step)
            sp = self.kin.plan_line(
                arm, q_cur, other_q, pos_xyz, r_step.as_quat(),
                current_pose_xyz_xyzw=[*pos_xyz, *prev_r.as_quat().tolist()],
                speed_scale=float(args.get("speed_scale", 1.0)),
                elbow_min_m=self.cfg.elbow_clearance_min_m, inter_arm_min_m=self.cfg.inter_arm_clearance_min_m,
                table_top_z_m=self._active_table_z(), open_jaws=False,
            )
            if sp["min_self_clearance_m"] < min_self:
                min_self, closest_pair = sp["min_self_clearance_m"], tuple(sp["closest_link_pair"])
            min_inter = min(min_inter, sp["min_inter_arm_clearance_m"])
            if len(sp["waypoints_q"]) > 1:
                all_wps.extend(sp["waypoints_q"][1:])
                q_cur = all_wps[-1]
            if sp["planned_fraction"] < 1.0 - 1e-6:
                stop_reason = sp["stop_reason"]
                break

        rcpt = self.backend.stream_joint_path(
            arm, all_wps, planned_path_kind="cartesian_line", target_pose_xyz_xyzw=[*pos_xyz, *r_step.as_quat().tolist()],
            line_start_xyz=pos_xyz, line_end_xyz=pos_xyz, min_self_clearance_m=min_self if math.isfinite(min_self) else None,
            closest_link_pair=closest_pair, min_inter_arm_clearance_m=min_inter if math.isfinite(min_inter) else None,
            max_ticks=int(args.get("max_ticks", 500)),
        )
        if stop_reason != "completed_trajectory" and rcpt.stop_reason == "completed_trajectory":
            rcpt = replace(rcpt, stop_reason=stop_reason)  # type: ignore[arg-type]
        return self._record_physical_receipt(replace(rcpt, tool="rotate_ee", detail=f"requested_angle_deg={angle_deg:.2f}; signed_segments={n_segs}"), round_idx)

    def _tool_gripper(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        max_ap = 0.10 if self.cfg.robot == "b601" else 0.088
        raw_map: dict[str, Any] = {}
        if isinstance(args.get("targets_width_m"), Mapping):
            raw_map.update(args["targets_width_m"])
        elif "arm" in args and "width_m" in args:
            raw_map[str(args["arm"])] = args["width_m"]
        else:
            raw_map.update({s: args[s] for s in ("left", "right") if s in args})
        if not raw_map:
            raise ValueError("Provide arm + width_m (float or 'open'/'close') or targets_width_m")

        targets: dict[str, float] = {}
        for side, val in raw_map.items():
            if side not in ("left", "right"):
                raise ValueError(f"Invalid gripper arm {side!r}")
            if isinstance(val, str):
                if val not in ("open", "close"):
                    raise ValueError(f"Invalid gripper preset {val!r}")
                targets[side] = max_ap if val == "open" else 0.0
            else:
                targets[side] = max(0.0, min(max_ap, float(val)))
            self._last_finger_targets[side] = targets[side]

        rcpt = self.backend.drive_gripper(targets, max_ticks=int(args.get("max_ticks", 25)))
        p_arm = next(iter(targets))
        post = self._enrich_proprio(self.backend.read_proprio() or {})["end_effectors"][p_arm]
        fgap = float(rcpt.finger_gap_m if rcpt.finger_gap_m is not None else post["finger_gap_m"])
        ftgt = float(rcpt.finger_target_sum_m if rcpt.finger_target_sum_m is not None else targets[p_arm])
        return self._record_physical_receipt(
            replace(rcpt, tool="gripper", finger_gap_m=round(fgap, 6), finger_target_sum_m=round(ftgt, 6), finger_excess_over_target_m=round(fgap - ftgt, 6)),
            round_idx,
        )

    def _tool_wait_ticks(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        return self._record_physical_receipt(replace(self.backend.hold_steps(max(1, min(500, int(args.get("ticks", 10))))), tool="wait_ticks"), round_idx)

    def _tool_kinematics_check(self, args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        arm = str(args.get("arm", "left"))
        state = self._enrich_proprio(self.backend.read_proprio() or {})["end_effectors"]
        other = "right" if arm == "left" else "left"
        start_q, other_q, cur_pose = state[arm]["joints_rad"], state[other]["joints_rad"], state[arm]["pose_xyz_xyzw"]
        if args.get("joints_rad") is not None:
            qc = [float(v) for v in args["joints_rad"]]
            clr = self.kin.clearance(qc, other_q, table_top_z_m=self._active_table_z()) if arm == "left" else self.kin.clearance(other_q, qc, table_top_z_m=self._active_table_z())
            return {"arm": arm, "fk": self.kin.fk(arm, qc), "clearance": clr}
        tgt_xyz, tgt_quat = self._extract_pose_arg(args, cur_pose)
        lr = self.kin.plan_line(
            arm, start_q, other_q, tgt_xyz, tgt_quat, current_pose_xyz_xyzw=cur_pose,
            speed_scale=float(args.get("speed_scale", 1.0)),
            elbow_min_m=self.cfg.elbow_clearance_min_m, inter_arm_min_m=self.cfg.inter_arm_clearance_min_m,
            table_top_z_m=self._active_table_z(), open_jaws=bool(args.get("open_jaws", False)),
        )
        return {
            "arm": arm, "current_pose_xyz_xyzw": cur_pose, "ik": self.kin.solve_ik(arm, tgt_xyz, tgt_quat, start_q),
            "line_plan": {k: (list(lr[k]) if k == "closest_link_pair" else lr[k]) for k in ("feasible", "planned_fraction", "stop_reason", "min_self_clearance_m", "closest_link_pair", "min_inter_arm_clearance_m", "min_table_clearance_m", "jaw_flipped_180")} | {"waypoint_count": len(lr["waypoints_q"])},
        }

    def _tool_project_camera(self, args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        cam_key, cam = self._resolve_camera(str(args.get("camera", "head")))
        k_mat, t_wc, w, h = cam["intrinsic"], cam["cam2world"], cam["width"], cam["height"]
        r_wc, p_wc = t_wc[:3, :3], t_wc[:3, 3]
        r_cw = r_wc.T
        out: dict[str, Any] = {"camera": cam_key, "obs_id": (self._last_obs or {}).get("obs_id"), "observation_stale": self._obs_dirty}

        pts_w = args.get("points_world") or ([args["point_world"]] if args.get("point_world") is not None else None)
        if pts_w:
            projected = []
            for pt in pts_w:
                pw = np.asarray(pt, dtype=np.float64).reshape(3)
                pc = r_cw @ (pw - p_wc)
                zc = float(pc[2])
                u, v = (float(k_mat[0, 0] * (pc[0] / zc) + k_mat[0, 2]), float(k_mat[1, 1] * (pc[1] / zc) + k_mat[1, 2])) if abs(zc) > 1e-8 else (float("nan"), float("nan"))
                projected.append({"point_world_m": pw.tolist(), "pixel_uv": [round(u, 3), round(v, 3)], "optical_z_m": round(zc, 6), "in_image": bool(zc > 1e-6 and 0.0 <= u < w and 0.0 <= v < h)})
            out["projected_points"] = projected

        px_list = args.get("pixels_uv") or ([args["pixel_uv"]] if args.get("pixel_uv") is not None else None)
        if px_list:
            plane_z, rays = args.get("plane_z_m"), []
            for uv in px_list:
                uf, vf = float(uv[0]), float(uv[1])
                dc = np.array([(uf - k_mat[0, 2]) / k_mat[0, 0], (vf - k_mat[1, 2]) / k_mat[1, 1], 1.0], dtype=np.float64)
                dw = r_wc @ (dc / float(np.linalg.norm(dc)))
                entry: dict[str, Any] = {"pixel_uv": [uf, vf], "ray_origin_world_m": [round(float(x), 6) for x in p_wc], "ray_dir_world": [round(float(x), 6) for x in dw]}
                if plane_z is not None and abs(float(dw[2])) > 1e-8:
                    s = (float(plane_z) - float(p_wc[2])) / float(dw[2])
                    if s > 0.0:
                        entry["plane_hit_world_m"] = [round(float(x), 6) for x in (p_wc + s * dw)]
                rays.append(entry)
            out["rays"] = rays
        return out

    def _tool_depth_query(self, args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        cam_key, cam = self._resolve_camera(str(args.get("camera", "head")))
        depth = cam.get("depth_m")
        if depth is None:
            raise RuntimeError(f"Depth array is unavailable for camera {cam_key!r}")
        k_mat, t_wc, (h, w) = cam["intrinsic"], cam["cam2world"], depth.shape
        if args.get("bbox_uv") is not None:
            b = [int(round(float(x))) for x in args["bbox_uv"]]
            u0, v0, u1, v1 = max(0, min(b[0], b[2])), max(0, min(b[1], b[3])), min(w - 1, max(b[0], b[2])), min(h - 1, max(b[1], b[3]))
        elif args.get("pixel_uv") is not None:
            uc, vc, rad = int(round(float(args["pixel_uv"][0]))), int(round(float(args["pixel_uv"][1]))), max(0, int(args.get("patch_radius_px", 2)))
            u0, u1, v0, v1 = max(0, uc - rad), min(w - 1, uc + rad), max(0, vc - rad), min(h - 1, vc + rad)
        else:
            raise ValueError("Provide pixel_uv or bbox_uv for depth_query")

        sub = np.asarray(depth[v0 : v1 + 1, u0 : u1 + 1], dtype=np.float64)
        vv, uu = np.mgrid[v0 : v1 + 1, u0 : u1 + 1]
        ok = np.isfinite(sub) & (sub > 0.03) & (sub < 5.0)
        if not np.any(ok):
            return {"camera": cam_key, "valid_pixels": 0, "obs_id": (self._last_obs or {}).get("obs_id")}
        z = sub[ok]
        pts_w = np.stack([(uu[ok] - k_mat[0, 2]) / k_mat[0, 0] * z, (vv[ok] - k_mat[1, 2]) / k_mat[1, 1] * z, z], axis=1) @ t_wc[:3, :3].T + t_wc[:3, 3]
        centroid = pts_w.mean(axis=0)
        res: dict[str, Any] = {
            "camera": cam_key, "obs_id": (self._last_obs or {}).get("obs_id"), "observation_stale": self._obs_dirty,
            "valid_pixels": int(z.size), "min_depth_m": round(float(z.min()), 6),
            "median_depth_m": round(float(np.median(z)), 6), "max_depth_m": round(float(z.max()), 6),
            "centroid_world_m": [round(float(v), 6) for v in centroid],
            "bounds_min_world_m": [round(float(v), 6) for v in pts_w.min(axis=0)],
            "bounds_max_world_m": [round(float(v), 6) for v in pts_w.max(axis=0)],
        }
        if pts_w.shape[0] >= 3:
            _, _, vt = np.linalg.svd(pts_w - centroid, full_matrices=False)
            nrm = -vt[2] if float(vt[2] @ (t_wc[:3, 3] - centroid)) < 0.0 else vt[2]
            res["plane_normal_world"] = [round(float(v), 6) for v in nrm]
            res["plane_residual_mad_m"] = round(float(1.4826 * np.median(np.abs((pts_w - centroid) @ nrm))), 6)
        return res

    def _tool_step_opponent(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        return self._record_physical_receipt(replace(self.backend.step_opponent_turn(max_ticks=int(args.get("max_ticks", 250))), tool="step_opponent"), round_idx)

    def _tool_finish_episode(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        self._finish_declared = True
        payload: dict[str, Any] = {
            "declared_finished": True,
            "round_idx": round_idx,
            "clock": self.backend.clock(),
            "summary": str(args.get("summary") or ""),
            "self_check": args.get("self_check"),
        }
        if isinstance(args.get("claimed_success"), bool):
            payload["claimed_success"] = args["claimed_success"]
        self.finish_payload = {
            k: v for k, v in args.items()
            if k in ("summary", "self_check", "claimed_success") and v is not None
        }
        write_json_atomic(self.run_dir / "public/control/policy-finish.json", payload)
        return {"declared_finished": True, "path": "/public/control/policy-finish.json"}

    def _tool_scene_read(self, _args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        if self.inspector is None:
            raise RuntimeError("SimInspector is not attached")
        return self.inspector.scene_read()

    def _tool_scene_read_all(self, _args: dict[str, Any], _round_idx: int | None) -> dict[str, Any]:
        if self.inspector is None:
            raise RuntimeError("SimInspector is not attached")
        return self.inspector.scene_export_all(self.run_dir / "public/task/scene_read_all")

    def _build_python_sandbox_cmd(self, public: Path, timeout_s: float) -> list[str]:
        cmd, path_env, py_path = public_sandbox(public)
        if self.cfg.experience_cards_dir and (exp_dir := Path(self.cfg.experience_cards_dir).resolve()).is_dir():
            cmd += ["--ro-bind", str(exp_dir), "/experience"]
        return cmd + [
            "--clearenv", "--setenv", "PATH", path_env, "--setenv", "PYTHONPATH", py_path,
            "--setenv", "HOME", "/work", "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--chdir", "/work", "--", "python3", "-B", "-u", "-c", _CHILD_RUNNER,
            "0", "/lib", str(int(math.ceil(timeout_s))),
        ]

    def _tool_run_python(self, args: dict[str, Any], round_idx: int | None) -> dict[str, Any]:
        code, timeout_s = str(args.get("code") or ""), max(1.0, min(120.0, float(args.get("timeout_s", 30.0))))
        allowed = sorted(name for name, sp in self._active_specs().items() if sp.atomic_for_python)
        public = self.run_dir / "public"
        for directory in ("work", "memory"):
            (public / directory).mkdir(parents=True, exist_ok=True)
        cmd = self._build_python_sandbox_cmd(public, timeout_s)
        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        from .observation_reads import ObservationReadTrace
        read_trace = ObservationReadTrace(self.run_dir, round_idx, 'generated_program_strace', public_prefix='/public/observations')
        try:
            proc = subprocess.Popen(read_trace.wrap(cmd), env={}, stdin=child_sock, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, start_new_session=True)
        except BaseException:
            read_trace.finish()
            parent_sock.close()
            raise
        finally:
            child_sock.close()
        parent_sock.setblocking(False)
        assert proc.stdout is not None and proc.stderr is not None
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)

        init_raw = json.dumps({"code": code, "allowed_tools": allowed}).encode("utf-8")
        out_buf, in_buf = bytearray(struct.pack(">I", len(init_raw)) + init_raw), bytearray()
        out_chunks, err_chunks, out_len, err_len, calls_made, done_msg = [], [], 0, 0, 0, None

        action_receipts = []
        sel = selectors.DefaultSelector()
        sel.register(parent_sock, selectors.EVENT_READ | selectors.EVENT_WRITE, "rpc")
        sel.register(proc.stdout, selectors.EVENT_READ, "stdout")
        sel.register(proc.stderr, selectors.EVENT_READ, "stderr")
        deadline, timed_out = time.monotonic() + timeout_s, False
        try:
            while sel.get_map():
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    timed_out = True
                    proc.kill()
                    break
                for key, mask in sel.select(timeout=min(0.1, rem)):
                    if key.data in ("stdout", "stderr"):
                        try:
                            chunk = os.read(key.fileobj.fileno(), 65536)  # type: ignore[union-attr]
                        except BlockingIOError:
                            continue
                        if not chunk:
                            sel.unregister(key.fileobj)
                        elif key.data == "stdout":
                            if out_len < 524288:
                                out_chunks.append(chunk[: 524288 - out_len])
                            out_len += len(chunk)
                        else:
                            if err_len < 262144:
                                err_chunks.append(chunk[: 262144 - err_len])
                            err_len += len(chunk)
                    else:
                        if (mask & selectors.EVENT_WRITE) and out_buf:
                            try:
                                del out_buf[: parent_sock.send(out_buf)]
                            except BlockingIOError:
                                pass
                            if not out_buf and parent_sock.fileno() != -1:
                                sel.modify(parent_sock, selectors.EVENT_READ, "rpc")
                        if mask & selectors.EVENT_READ:
                            try:
                                data = parent_sock.recv(65536)
                            except BlockingIOError:
                                continue
                            if not data:
                                sel.unregister(parent_sock)
                                continue
                            in_buf.extend(data)
                            while len(in_buf) >= 4:
                                (mlen,) = struct.unpack(">I", bytes(in_buf[:4]))
                                if mlen > 2 * 1024 * 1024:
                                    raise ValueError("program RPC message exceeds 2 MiB")
                                if len(in_buf) < 4 + mlen:
                                    break
                                msg = json.loads(bytes(in_buf[4 : 4 + mlen]).decode("utf-8"))
                                del in_buf[: 4 + mlen]
                                if msg.get("op") == "done":
                                    done_msg = msg
                                elif msg.get("op") == "call":
                                    if msg.get("name") not in allowed:
                                        rep = {"ok": False, "error": "tool unavailable in program"}
                                    elif calls_made >= MAX_PYTHON_TOOL_CALLS:
                                        rep = {"ok": False, "error": f"Exceeded max atomic tool calls ({MAX_PYTHON_TOOL_CALLS})"}
                                    else:
                                        calls_made += 1
                                        try:
                                            value = self.invoke(msg["name"], dict(msg.get("args") or {}), round_idx=round_idx)
                                            if isinstance(value, dict) and "action_id" in value:
                                                action_receipts.append(value)
                                            rep = {"ok": True, "result": value}
                                        except Exception as exc:
                                            rep = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                                    rb = json.dumps(rep, ensure_ascii=False).encode("utf-8")
                                    out_buf.extend(struct.pack(">I", len(rb)) + rb)
                                    sel.modify(parent_sock, selectors.EVENT_READ | selectors.EVENT_WRITE, "rpc")
        finally:
            sel.close()
            parent_sock.close()
            proc.stdout.close()
            proc.stderr.close()
            if proc.poll() is None:
                proc.kill()
            rc = proc.wait(timeout=5)
            read_trace.finish()

        stdout_s, stderr_s = b"".join(out_chunks).decode("utf-8", "replace"), b"".join(err_chunks).decode("utf-8", "replace")
        if timed_out or done_msg is None:
            err = f"Timeout after {timeout_s:.1f}s" if timed_out else f"Subprocess exited with code {rc}"
            return {"ok": False, "error": err, "tool_calls_made": calls_made, "action_receipts": action_receipts, "stdout": stdout_s, "stderr": stderr_s}
        return {"ok": bool(done_msg.get("ok")), "result": done_msg.get("result"), "error": done_msg.get("error"), "traceback": done_msg.get("traceback"), "tool_calls_made": calls_made, "action_receipts": action_receipts, "stdout": stdout_s, "stderr": stderr_s}

    def invoke(self, name: str, args: dict[str, Any], *, round_idx: int | None = None) -> dict[str, Any]:
        active = self._active_specs()
        if name not in active:
            if name in self._specs:
                raise PermissionError(f"Tool {name!r} is disabled under current capabilities/config")
            raise ValueError(f"Unknown tool {name!r}")
        return active[name].handler(dict(args or {}), round_idx)

    def _build_specs(self) -> dict[str, ToolSpec]:
        num_arr = {"type": "array", "items": {"type": "number"}}
        specs = [
            ToolSpec("observe", "Capture fresh RGB(-D) camera frames and publish observation packet.", {"type": "object", "properties": {"reason": {"type": "string"}}}, self._tool_observe),
            ToolSpec("robot_state", "Read measured joint angles, velocities, efforts, finger gap/excess, FK poses, and clearances.", {"type": "object", "properties": {}}, self._tool_robot_state),
            ToolSpec("move_line", "Stream a single-arm straight Cartesian line with continuous-branch IK and collision guards.", {"type": "object", "properties": {"arm": {"type": "string", "enum": ["left", "right"]}, "pose_xyz_xyzw": num_arr, "target_xyz": num_arr, "orientation_xyzw": num_arr, "speed_scale": {"type": "number"}, "open_jaws": {"type": "boolean"}, "max_ticks": {"type": "integer"}}, "required": ["arm"]}, self._tool_move_line),
            ToolSpec("move_joints", "Stream a single-arm joint-space interpolated trajectory within URDF limits.", {"type": "object", "properties": {"arm": {"type": "string", "enum": ["left", "right"]}, "target_joints_rad": num_arr, "speed_scale": {"type": "number"}, "max_ticks": {"type": "integer"}}, "required": ["arm", "target_joints_rad"]}, self._tool_move_joints),
            ToolSpec("rotate_ee", "Rotate end-effector in place; magnitudes > 179 deg split into signed segments to preserve turn direction.", {"type": "object", "properties": {"arm": {"type": "string", "enum": ["left", "right"]}, "angle_deg": {"type": "number"}, "axis": {"type": "string"}, "frame": {"type": "string", "enum": ["local", "world"]}, "speed_scale": {"type": "number"}, "max_ticks": {"type": "integer"}}, "required": ["arm", "angle_deg"]}, self._tool_rotate_ee),
            ToolSpec("gripper", "Command left/right gripper aperture in metres or 'open'/'close' preset.", {"type": "object", "properties": {"arm": {"type": "string", "enum": ["left", "right"]}, "width_m": {"type": ["number", "string"]}, "targets_width_m": {"type": "object"}, "max_ticks": {"type": "integer"}}}, self._tool_gripper),
            ToolSpec("wait_ticks", "Hold measured joint positions for N control ticks.", {"type": "object", "properties": {"ticks": {"type": "integer"}}, "required": ["ticks"]}, self._tool_wait_ticks),
            ToolSpec("kinematics_check", "Dry-run URDF FK/IK, straight-line feasible fraction, and link clearances without driving the robot.", {"type": "object", "properties": {"arm": {"type": "string", "enum": ["left", "right"]}, "pose_xyz_xyzw": num_arr, "target_xyz": num_arr, "orientation_xyzw": num_arr, "open_jaws": {"type": "boolean"}}, "required": ["arm"]}, self._tool_kinematics_check),
            ToolSpec("project_camera", "Project 3D world points to RGB pixels or cast calibrated RGB pixel rays (no depth required).", {"type": "object", "properties": {"camera": {"type": "string"}, "points_world": {"type": "array", "items": num_arr}, "pixels_uv": {"type": "array", "items": num_arr}, "plane_z_m": {"type": "number"}}, "required": ["camera"]}, self._tool_project_camera),
            ToolSpec("depth_query", "Back-project pixel or bounding-box metric depth to 3D world points, centroid, and local plane normal.", {"type": "object", "properties": {"camera": {"type": "string"}, "pixel_uv": num_arr, "bbox_uv": num_arr, "patch_radius_px": {"type": "integer"}}, "required": ["camera"]}, self._tool_depth_query, requires=("depth_camera",)),
            ToolSpec("step_opponent", "Advance scripted opponent turn in interactive tasks.", {"type": "object", "properties": {"max_ticks": {"type": "integer"}}}, self._tool_step_opponent, requires=("scripted_opponent",)),
            ToolSpec("finish_episode", "Write policy completion declaration to /public/control/policy-finish.json.", {"type": "object", "properties": {"summary": {"type": "string"}, "self_check": {"type": "object"}, "claimed_success": {"type": "boolean"}}}, self._tool_finish_episode, atomic_for_python=False),
            ToolSpec("run_python", "Execute closed-loop Python script in isolated RLIMIT subprocess (up to 80 atomic calls).", {"type": "object", "properties": {"code": {"type": "string"}, "timeout_s": {"type": "number"}}, "required": ["code"]}, self._tool_run_python, atomic_for_python=False),
        ]
        if self.cfg.info_mode != "sensor_only":
            specs.append(ToolSpec("scene_read", "Read object poses and dimensions directly from the simulator.", {"type": "object", "properties": {}}, self._tool_scene_read))
        if self.cfg.info_mode == "full_feasibility":
            specs.append(ToolSpec("scene_read_all", "Export full scene USD, meshes, physics parameters, and task source to public/task/scene_read_all.", {"type": "object", "properties": {}}, self._tool_scene_read_all))
        return {s.name: s for s in specs}

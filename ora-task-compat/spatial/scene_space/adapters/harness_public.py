"""Simulation adapter: reads a Zoetic task run's `public/` directory and nothing else.

`public/` is exactly what the model's sandbox sees in sensor-only mode (仅传感器模式):
observation packets (RGB JPEG, float32 depth NPZ, camera calibration, robot readings,
the public part of the action receipt), the per-round history, and the robot's design
files.  This adapter refuses to be pointed at anything else: it never opens `private-*`,
`receipts/`, `controller/` or any simulator file.

The same records could be produced live by M04 (observation publishing); this file is
the offline form used for replay.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from typing import Dict, Iterator, List, Optional

import numpy as np

from ..frames import ActionRecord, ArmState, CameraFrame, Event, Snapshot
from ..robot_model import ArmKinematics, RobotModel

FIXED_CAMERAS = ("head",)          # everything else is mounted on an arm (pose from kinematics)


def _read_depth(path):
    with zipfile.ZipFile(path) as z:
        name = "depth.npy" if "depth.npy" in z.namelist() else z.namelist()[0]
        return np.load(io.BytesIO(z.read(name)), allow_pickle=False)


def _read_rgb(path):
    try:
        from PIL import Image       # optional: colour is only used for display
    except Exception:
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _arm_state(d) -> ArmState:
    return ArmState(
        ee_pose_xyz_xyzw=np.asarray(d["pose_xyz_xyzw"], float),
        joint_q=np.asarray(d["arm_joint_qpos"], float) if d.get("arm_joint_qpos") is not None else None,
        finger_q=np.asarray(d["gripper_finger_qpos"], float) if d.get("gripper_finger_qpos") is not None else None,
        gripper_opening=d.get("gripper"))


class HarnessPublicRun:
    def __init__(self, public_dir, load_rgb=True):
        public_dir = os.path.abspath(public_dir)
        if os.path.basename(public_dir.rstrip("/")) != "public":
            raise ValueError("point this adapter at a run's public/ directory (what the model sees), got %s" % public_dir)
        self.public = public_dir
        self.load_rgb = load_rgb
        self._packets = self._load_packets()
        self._targets, self._rounds, self._tools = self._index_history()

    # ----------------------------------------------------------- reading
    def _path(self, sandbox_path):
        parts = [p for p in sandbox_path.split("/") if p]
        if any(p in ("..", ".") for p in parts):
            raise ValueError("bad sandbox path")
        return os.path.join(self.public, *parts)

    def _load_packets(self):
        root = os.path.join(self.public, "observations")
        out = []
        for name in os.listdir(root):
            p = os.path.join(root, name, "packet.json")
            if os.path.isfile(p):
                with open(p) as f:
                    out.append(json.load(f))
        out.sort(key=lambda p: p["sequence"])
        return out

    def _index_history(self):
        """action_id -> commanded target pose per arm; observation_id -> round; action_id -> tool name."""
        targets, rounds, tools = {}, {}, {}
        hdir = os.path.join(self.public, "history")
        if not os.path.isdir(hdir):
            return targets, rounds, tools
        for name in sorted(os.listdir(hdir)):
            if not name.startswith("round-"):
                continue
            with open(os.path.join(hdir, name)) as f:
                h = json.load(f)
            rnd = h.get("round")
            for tr in h.get("tool_results") or []:
                res = tr.get("result") if isinstance(tr.get("result"), dict) else {}
                oid = res.get("observation_id") or (res.get("packet") or {}).get("observation_id")
                if oid:
                    rounds[oid] = rnd
                ar = res.get("action_result") or {}
                aid = ar.get("action_id")
                if aid:
                    tools[aid] = tr.get("name", "")
                    comp = ((res.get("tool_result") or {}).get("compiled_pose") or {}).get("targets") or {}
                    t = {arm: np.asarray(v["target_pose_xyz_xyzw"], float) for arm, v in comp.items()
                         if isinstance(v, dict) and v.get("target_pose_xyz_xyzw") is not None}
                    if t:
                        targets[aid] = t
                for st in res.get("stages") or []:
                    if isinstance(st, dict) and st.get("action_id"):
                        tools[st["action_id"]] = "%s:%s" % (tr.get("name", ""), st.get("stage", ""))
        return targets, rounds, tools

    # ----------------------------------------------------------- records
    def n_events(self):
        return len(self._packets)

    def robot_design(self):
        return os.path.join(self.public, "robot", "design", "robot.urdf")

    def kinematics(self, cache_dir=None, sample_cell_m=0.008) -> Dict[str, ArmKinematics]:
        """Arm self-models from the public design files; bases estimated from public readings."""
        urdf = self.robot_design()
        cache = os.path.join(cache_dir, "robot-surface-%d.npz" % int(sample_cell_m * 1e4)) if cache_dir else None
        model = RobotModel.from_urdf(urdf, sample_cell_m=sample_cell_m, cache_path=cache)
        with open(os.path.join(self.public, "robot", "geometry-index.json")) as f:
            gi = json.load(f)
        ee_link = gi.get("controlled_link", "gripper_end")
        arm_joints = [n for n, j in model.joints.items() if j.kind in ("revolute", "continuous")]
        finger_joints = [n for n, j in model.joints.items() if j.kind == "prismatic"]
        kin = {}
        arms = list(self._packets[0]["proprioception"]["end_effectors"].keys())
        for arm in arms:
            k = ArmKinematics(model, arm_joints, finger_joints, ee_link)
            if gi.get("local_approach_axis") is not None:
                k.approach_axis_ee = np.asarray(gi["local_approach_axis"], float)
            if gi.get("local_closing_axis") is not None:
                k.closing_axis_ee = np.asarray(gi["local_closing_axis"], float)
            samples = []
            for p in self._packets[:1]:        # the first reading is enough; later ones only check it
                e = p["proprioception"]["end_effectors"][arm]
                samples.append((e["arm_joint_qpos"], e["pose_xyz_xyzw"]))
            k.estimate_base(samples)
            kin[arm] = k
        return kin

    def snapshot(self, packet) -> Snapshot:
        frames = []
        for cam, meta in packet["cameras"].items():
            files = meta["files"]
            if "depth" not in files:
                continue
            with open(self._path(files["calibration"]["path"])) as f:
                cal = json.load(f)
            depth = _read_depth(self._path(files["depth"]["path"]))
            rgb = _read_rgb(self._path(files["rgb"]["path"])) if self.load_rgb else None
            frames.append(CameraFrame(
                camera=cam, depth_m=depth, K=np.asarray(cal["intrinsic_cv"], float),
                T_world_cam=np.asarray(cal["cam2world_cv"], float), stamp_s=float(packet["simulation_seconds"]),
                rgb=rgb, pose_source="fixed_calibration" if cam in FIXED_CAMERAS else "kinematics",
                pose_sigma_m=0.0, depth_sigma_m=0.0))
        frames.sort(key=lambda f: (f.pose_source != "fixed_calibration", f.camera))
        arms = {a: _arm_state(d) for a, d in packet["proprioception"]["end_effectors"].items()}
        return Snapshot(packet["observation_id"], int(packet["sequence"]), float(packet["simulation_seconds"]), frames, arms)

    def action(self, packet) -> Optional[ActionRecord]:
        ar = packet.get("action_result")
        if not ar:
            return None
        r = ar.get("result") or {}
        name = r.get("action", "")
        kind = {"move_pose": "move", "set_gripper": "gripper", "wait": "wait", "recover_motion": "recover"}.get(name, "other")
        arms = list(r.get("target_arms") or [])
        aid = r.get("action_id") or ar.get("action_id")
        code = r.get("failure_code")
        status = r.get("execution_status", "unknown")
        rec = ActionRecord(action_id=aid, kind=kind, arms=arms, status=status, failure_code=code,
                           tool_name=self._tools.get(aid, name))
        for side, key in (("before", "before"), ("after", "after")):
            for arm, d in (r.get(key) or {}).items():
                getattr(rec, side)[arm] = _arm_state(d)
        rec.target_pose = dict(self._targets.get(aid, {}))
        for arm in arms:
            d = (r.get("gripper_directives") or {}).get(arm)
            if kind == "gripper" and d is not None:
                rec.gripper_command[arm] = float(d)
            go = ((r.get("arms") or {}).get(arm) or {}).get("gripper_outcome") or {}
            if go.get("state"):
                rec.gripper_outcome[arm] = go["state"]
        lm = r.get("line_motion") if isinstance(r.get("line_motion"), dict) else {}
        ex = lm.get("executed") or {}
        rec.stalled = bool(code == "controller_stalled" or ex.get("stalled"))
        rec.executed = status not in ("plan_rejected", "planner_failed")
        rec.raw = {"line_blocked": (lm.get("blocked") or {}).get("reason"),
                   "planned_fraction": lm.get("planned_fraction"),
                   "interaction": {a: ((r.get("arms") or {}).get(a) or {}).get("interaction") for a in arms}}
        return rec

    def events(self, limit=None) -> Iterator[Event]:
        for i, p in enumerate(self._packets):
            if limit is not None and i >= limit:
                return
            yield Event(snapshot=self.snapshot(p), action=self.action(p), round_index=self._rounds.get(p["observation_id"]))

"""Real-robot adapter: the interface a robot has to provide, and a reader for data recorded
to a folder in that form.

STATUS: there is no real robot to test against.  The reader is exercised only with folders
exported from simulated runs (`export_from_harness_public`), which proves the code path and
the hand-eye arithmetic but says nothing about real depth noise, holes, calibration error
or time skew.  See UNVERIFIED below.

Folder layout
-------------
<root>/rig.json
    {
      "frame": "robot world frame, metres, +z up",
      "robot": {
        "urdf": "robot/robot.urdf",                  # the robot's own design files
        "arms": {"left": {"arm_joints": [...], "finger_joints": [...], "ee_link": "...",
                          "T_world_base": 4x4 or null,        # null = estimate from readings
                          "approach_axis_ee": [x,y,z], "closing_axis_ee": [x,y,z]}}
      },
      "cameras": {
        "head":       {"mount": "fixed",    "K": 3x3, "T_world_cam": 4x4,
                       "pose_sigma_m": 0.003, "depth_sigma_at_1m_m": 0.002, "bottom_rows_invalid": 0},
        "left_wrist": {"mount": "arm:left", "K": 3x3, "T_ee_cam": 4x4, ...}     # hand-eye result
      }
    }
<root>/robot/robot.urdf (+ meshes it references)
<root>/steps/<NNNNNN>/state.json
    {"stamp_s": 12.34,
     "arms": {"left": {"ee_pose_xyz_xyzw": [7], "joint_q": [..], "finger_q": [..], "gripper_opening": 0..1}}}
<root>/steps/<NNNNNN>/action.json            (optional) the action executed just before this step:
    {"action_id": "...", "kind": "move|gripper|wait|recover|other", "arms": ["left"], "status": "reached|not_reached|...",
     "failure_code": null, "stalled": false, "executed": true, "tool_name": "...",
     "before": {arm: <arm state>}, "after": {arm: <arm state>},
     "target_pose": {arm: [7]}, "gripper_command": {arm: 0..1}, "gripper_outcome": {arm: "stalled_before_target|reached_target"}}
<root>/steps/<NNNNNN>/<camera>/depth.npy | depth.npz      float32 metres, optical Z (uint16 + "depth_scale_m" in rig also accepted)
<root>/steps/<NNNNNN>/<camera>/rgb.jpg                     optional
<root>/steps/<NNNNNN>/<camera>/calibration.json            optional per-step override {"K":..., "T_world_cam":...}

A live robot loop would build the same Snapshot / ActionRecord objects directly (see
`RealRobotSource`) instead of writing files.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import zipfile
from typing import Dict, Iterator, Optional, Protocol

import numpy as np

from ..frames import ActionRecord, ArmState, CameraFrame, Event, Snapshot
from ..geometry import inv_T, pose_to_T
from ..robot_model import ArmKinematics, RobotModel

UNVERIFIED = [
    "real depth noise and holes: free-space carving and the 2-points-per-voxel rule were tuned on noise-free simulated depth",
    "reflective / transparent / dark objects (missing depth) are simply not reconstructed",
    "camera pose error: fixed-camera extrinsics and wrist hand-eye calibration are taken as given; an error shifts every lump",
    "time skew between depth frames and joint readings while the arm is still moving (robot masking uses the readings)",
    "robot masking uses the URDF meshes; cables, camera brackets and anything not in the URDF will appear as lumps near the arm",
    "gripper outcome labels (stalled_before_target / reached_target) must be produced by the real gripper driver",
    "a table that is not level in the robot frame: the grid assumes world +z is the table normal (tilt is reported, not corrected)",
]


class RealRobotSource(Protocol):
    """What a live robot loop must provide (same content as the folder layout)."""

    def kinematics(self, cache_dir: Optional[str] = None) -> Dict[str, ArmKinematics]: ...

    def snapshot(self) -> Snapshot:
        """Capture all cameras and the robot's own readings now (arm at rest)."""

    def last_action(self) -> Optional[ActionRecord]:
        """The action executed since the previous snapshot, with its outcome; None if none."""


def _arm_state(d) -> ArmState:
    g = lambda k: np.asarray(d[k], float) if d.get(k) is not None else None
    return ArmState(ee_pose_xyz_xyzw=np.asarray(d["ee_pose_xyz_xyzw"], float), joint_q=g("joint_q"),
                    finger_q=g("finger_q"), gripper_opening=d.get("gripper_opening"))


def _arm_json(s: ArmState):
    t = lambda a: None if a is None else [float(x) for x in a]
    return {"ee_pose_xyz_xyzw": t(s.ee_pose_xyz_xyzw), "joint_q": t(s.joint_q), "finger_q": t(s.finger_q),
            "gripper_opening": None if s.gripper_opening is None else float(s.gripper_opening)}


def _load_depth(folder, scale):
    for name in ("depth.npy", "depth.npz"):
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            continue
        if name.endswith(".npy"):
            d = np.load(p, allow_pickle=False)
        else:
            with zipfile.ZipFile(p) as z:
                member = next(n for n in z.namelist() if n.endswith(".npy"))
                d = np.load(io.BytesIO(z.read(member)), allow_pickle=False)
        if d.dtype.kind in "ui":
            d = d.astype(np.float32) * float(scale or 0.001)
            d[d <= 0] = np.nan
        return d.astype(np.float32)
    return None


class RecordedFolder:
    def __init__(self, root, load_rgb=True):
        self.root = os.path.abspath(root)
        with open(os.path.join(self.root, "rig.json")) as f:
            self.rig = json.load(f)
        self.load_rgb = load_rgb
        self._steps = sorted(d for d in os.listdir(os.path.join(self.root, "steps"))
                             if os.path.isfile(os.path.join(self.root, "steps", d, "state.json")))

    def n_events(self):
        return len(self._steps)

    def _state(self, step):
        with open(os.path.join(self.root, "steps", step, "state.json")) as f:
            return json.load(f)

    def kinematics(self, cache_dir=None, sample_cell_m=0.008):
        r = self.rig["robot"]
        cache = os.path.join(cache_dir, "robot-surface-%d.npz" % int(sample_cell_m * 1e4)) if cache_dir else None
        model = RobotModel.from_urdf(os.path.join(self.root, r["urdf"]), sample_cell_m=sample_cell_m, cache_path=cache)
        first = self._state(self._steps[0])
        kin = {}
        for arm, a in r["arms"].items():
            k = ArmKinematics(model, a["arm_joints"], a["finger_joints"], a["ee_link"])
            if a.get("approach_axis_ee") is not None:
                k.approach_axis_ee = np.asarray(a["approach_axis_ee"], float)
            if a.get("closing_axis_ee") is not None:
                k.closing_axis_ee = np.asarray(a["closing_axis_ee"], float)
            if a.get("T_world_base") is not None:
                k.T_world_base, k.base_source, k.base_residual_m = np.asarray(a["T_world_base"], float), "given in rig.json", 0.0
            else:
                s = first["arms"][arm]
                k.estimate_base([(s["joint_q"], s["ee_pose_xyz_xyzw"])])
            kin[arm] = k
        return kin

    def snapshot(self, i) -> Snapshot:
        step = self._steps[i]
        st = self._state(step)
        arms = {a: _arm_state(d) for a, d in st["arms"].items()}
        frames = []
        for cam, c in self.rig["cameras"].items():
            folder = os.path.join(self.root, "steps", step, cam)
            if not os.path.isdir(folder):
                continue
            depth = _load_depth(folder, c.get("depth_scale_m"))
            if depth is None:
                continue
            K, T = np.asarray(c["K"], float), None
            over = os.path.join(folder, "calibration.json")
            if os.path.exists(over):
                with open(over) as f:
                    o = json.load(f)
                K = np.asarray(o.get("K", K), float)
                T = np.asarray(o["T_world_cam"], float) if o.get("T_world_cam") is not None else None
            mount = c.get("mount", "fixed")
            if T is None:
                if mount == "fixed":
                    T = np.asarray(c["T_world_cam"], float)
                else:                                   # wrist camera: robot reading x hand-eye calibration
                    T = pose_to_T(arms[mount.split(":", 1)[1]].ee_pose_xyz_xyzw) @ np.asarray(c["T_ee_cam"], float)
            rgb = None
            rp = os.path.join(folder, "rgb.jpg")
            if self.load_rgb and os.path.exists(rp):
                try:
                    from PIL import Image
                    with Image.open(rp) as im:
                        rgb = np.asarray(im.convert("RGB"))
                except Exception:
                    rgb = None
            frames.append(CameraFrame(camera=cam, depth_m=depth, K=K, T_world_cam=T, stamp_s=float(st.get("stamp_s", i)),
                                      rgb=rgb, pose_source="fixed_calibration" if mount == "fixed" else "kinematics",
                                      pose_sigma_m=float(c.get("pose_sigma_m", 0.0)),
                                      depth_sigma_m=float(c.get("depth_sigma_at_1m_m", 0.0)),
                                      bottom_rows_invalid=int(c.get("bottom_rows_invalid", 0))))
        frames.sort(key=lambda f: (f.pose_source != "fixed_calibration", f.camera))
        return Snapshot(step, i, float(st.get("stamp_s", i)), frames, arms)

    def action(self, i) -> Optional[ActionRecord]:
        p = os.path.join(self.root, "steps", self._steps[i], "action.json")
        if not os.path.exists(p):
            return None
        with open(p) as f:
            a = json.load(f)
        rec = ActionRecord(action_id=a["action_id"], kind=a["kind"], arms=list(a.get("arms") or []),
                           status=a.get("status", "unknown"), failure_code=a.get("failure_code"),
                           stalled=bool(a.get("stalled")), executed=bool(a.get("executed", True)),
                           tool_name=a.get("tool_name", ""))
        rec.before = {k: _arm_state(v) for k, v in (a.get("before") or {}).items()}
        rec.after = {k: _arm_state(v) for k, v in (a.get("after") or {}).items()}
        rec.target_pose = {k: np.asarray(v, float) for k, v in (a.get("target_pose") or {}).items()}
        rec.gripper_command = {k: float(v) for k, v in (a.get("gripper_command") or {}).items()}
        rec.gripper_outcome = dict(a.get("gripper_outcome") or {})
        return rec

    def events(self, limit=None) -> Iterator[Event]:
        for i in range(len(self._steps)):
            if limit is not None and i >= limit:
                return
            yield Event(snapshot=self.snapshot(i), action=self.action(i))


def export_from_harness_public(public_dir, out_root, limit=None):
    """Write a simulated run in the real-robot folder layout (test fixture for this adapter).

    Wrist camera poses are NOT copied per step: one hand-eye transform is derived from the first
    step and every later pose is recomputed from the robot's reported end-effector pose, as a real
    robot would.  Returns the worst disagreement with the run's own per-step calibration.
    """
    from .harness_public import FIXED_CAMERAS, HarnessPublicRun
    run = HarnessPublicRun(public_dir, load_rgb=False)
    kin = run.kinematics()
    os.makedirs(os.path.join(out_root, "steps"), exist_ok=True)
    shutil.copytree(os.path.join(public_dir, "robot", "design"), os.path.join(out_root, "robot"), dirs_exist_ok=True)
    rig = {"frame": "robot world frame, metres, +z up", "source": "exported from a simulated run for adapter testing",
           "robot": {"urdf": "robot/robot.urdf", "arms": {}}, "cameras": {}}
    for arm, k in kin.items():
        rig["robot"]["arms"][arm] = {"arm_joints": k.arm_joints, "finger_joints": k.finger_joints, "ee_link": k.ee_link,
                                     "T_world_base": None,
                                     "approach_axis_ee": None if k.approach_axis_ee is None else k.approach_axis_ee.tolist(),
                                     "closing_axis_ee": None if k.closing_axis_ee is None else k.closing_axis_ee.tolist()}
    worst = 0.0
    for i, ev in enumerate(run.events(limit=limit)):
        sdir = os.path.join(out_root, "steps", "%06d" % i)
        os.makedirs(sdir, exist_ok=True)
        with open(os.path.join(sdir, "state.json"), "w") as f:
            json.dump({"stamp_s": ev.snapshot.stamp_s, "arms": {a: _arm_json(s) for a, s in ev.snapshot.arms.items()}}, f)
        for fr in ev.snapshot.frames:
            cdir = os.path.join(sdir, fr.camera)
            os.makedirs(cdir, exist_ok=True)
            np.save(os.path.join(cdir, "depth.npy"), fr.depth_m, allow_pickle=False)
            if fr.camera not in rig["cameras"]:
                if fr.camera in FIXED_CAMERAS:
                    rig["cameras"][fr.camera] = {"mount": "fixed", "K": fr.K.tolist(), "T_world_cam": fr.T_world_cam.tolist()}
                else:
                    arm = fr.camera.split("_")[0]
                    T_ee_cam = inv_T(pose_to_T(ev.snapshot.arms[arm].ee_pose_xyz_xyzw)) @ fr.T_world_cam
                    rig["cameras"][fr.camera] = {"mount": "arm:" + arm, "K": fr.K.tolist(), "T_ee_cam": T_ee_cam.tolist()}
            c = rig["cameras"][fr.camera]
            if c["mount"] != "fixed":
                T = pose_to_T(ev.snapshot.arms[c["mount"].split(":")[1]].ee_pose_xyz_xyzw) @ np.asarray(c["T_ee_cam"])
                worst = max(worst, float(np.linalg.norm(T[:3, 3] - fr.T_world_cam[:3, 3])))
        a = ev.action
        if a is not None:
            with open(os.path.join(sdir, "action.json"), "w") as f:
                json.dump({"action_id": a.action_id, "kind": a.kind, "arms": a.arms, "status": a.status,
                           "failure_code": a.failure_code, "stalled": a.stalled, "executed": a.executed,
                           "tool_name": a.tool_name,
                           "before": {k: _arm_json(v) for k, v in a.before.items()},
                           "after": {k: _arm_json(v) for k, v in a.after.items()},
                           "target_pose": {k: [float(x) for x in v] for k, v in a.target_pose.items()},
                           "gripper_command": a.gripper_command, "gripper_outcome": a.gripper_outcome}, f)
    with open(os.path.join(out_root, "rig.json"), "w") as f:
        json.dump(rig, f, indent=1)
    return {"steps": i + 1, "wrist_pose_recomputed_worst_error_m": worst}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Export a simulated run's public/ directory in the real-robot folder layout")
    ap.add_argument("--public", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    print(json.dumps(export_from_harness_public(a.public, a.out, a.limit)))

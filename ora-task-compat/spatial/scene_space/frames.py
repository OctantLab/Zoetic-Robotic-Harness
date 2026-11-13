"""Input data structures of the scene space ("任务空间").

Pure Python + NumPy.  Nothing here knows about Isaac, ORA, RoboDojo or any simulator:
a simulated run and a real robot both have to be turned into these records by an adapter.

Conventions (shared with the other spatial prototypes, see
collab/notes/20261113-spatial-公共约定.md):
  * world frame: metres, right-handed, +z up (gravity along -z).  It is whatever frame the
    robot reports its end-effector pose in; the scene space never needs another frame.
  * camera frame: OpenCV (x right, y down, z forward).  `T_world_cam` maps camera -> world.
  * depth: float32 metres along the optical axis (Z), same pixel grid as the intrinsics.
    Non-finite or <= 0 means "no return".
  * quaternions: xyzw.
Every number stored downstream of these records is an estimate from sensors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class CameraFrame:
    camera: str                       # e.g. "head", "left_wrist"
    depth_m: np.ndarray               # (H, W) float32, optical Z, metres
    K: np.ndarray                     # (3, 3) pinhole intrinsics for the depth pixel grid
    T_world_cam: np.ndarray           # (4, 4) camera -> world
    stamp_s: float = 0.0              # capture time on the run's own clock
    rgb: Optional[np.ndarray] = None  # (H, W, 3) uint8, optional (only used for colouring)
    pose_source: str = "unknown"      # "fixed_calibration" | "kinematics" | "estimated" | ...
    pose_sigma_m: float = 0.0         # stated 1-sigma position uncertainty of the camera pose
    depth_sigma_m: float = 0.0        # stated 1-sigma depth noise at 1 m (0 = not stated)
    bottom_rows_invalid: int = 0      # rows at the bottom that are an overlay, not geometry


@dataclass
class ArmState:
    ee_pose_xyz_xyzw: np.ndarray                  # (7,) pose of the controlled link in world
    joint_q: Optional[np.ndarray] = None          # arm joints, rad
    finger_q: Optional[np.ndarray] = None         # finger joints, m (prismatic) or rad
    gripper_opening: Optional[float] = None       # normalised 0 closed .. 1 open (measured)


@dataclass
class Snapshot:
    """Everything sensed at one instant: some camera frames plus the robot's own readings."""
    snapshot_id: str
    seq: int
    stamp_s: float
    frames: List[CameraFrame]
    arms: Dict[str, ArmState] = field(default_factory=dict)


@dataclass
class ActionRecord:
    """One executed (or attempted) action as the robot side reported it.

    Only what the model itself can see belongs here: the command, the measured robot
    state before/after, and the execution outcome.  No simulator-internal state.
    """
    action_id: str
    kind: str                                   # "move" | "gripper" | "wait" | "recover" | "other"
    arms: List[str]
    status: str = "unknown"                     # e.g. reached / not_reached / plan_rejected / planner_failed
    failure_code: Optional[str] = None
    before: Dict[str, ArmState] = field(default_factory=dict)
    after: Dict[str, ArmState] = field(default_factory=dict)
    target_pose: Dict[str, np.ndarray] = field(default_factory=dict)   # commanded pose per arm (7,)
    gripper_command: Dict[str, float] = field(default_factory=dict)    # commanded opening per arm
    gripper_outcome: Dict[str, str] = field(default_factory=dict)      # e.g. reached_target / stalled_before_target
    stalled: bool = False                       # controller reported the arm stopped short
    executed: bool = True                       # False when rejected before any motion
    tool_name: str = ""
    raw: Optional[dict] = None                  # small adapter-specific extras (never simulator state)


@dataclass
class Event:
    """One step of a recorded timeline: an optional action followed by a snapshot."""
    snapshot: Snapshot
    action: Optional[ActionRecord] = None
    round_index: Optional[int] = None

"""The robot rig: where each arm base and each camera sits. Pure Python + NumPy.

A rig holds only robot-side calibration: arm base poses, the fixed transform
from each arm's tip link to its wrist camera (hand-eye), fixed camera poses,
the up direction and the declared workspace. It holds nothing about the scene.

On a real robot these numbers come from an extrinsic / hand-eye calibration.
In the simulator they can be recovered from one observation of the same run
(see adapters/sim_harness.estimate_rig).
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .kinematics import Arm


@dataclass
class ArmRig:
    name: str
    urdf: str                           # path to the robot's own URDF
    tip_link: str
    T_ref_base: np.ndarray              # arm base in the reference frame
    camera: str = ''                    # wrist camera name, '' if none
    T_tip_cam: np.ndarray = None        # camera (OpenCV optical axes) in the tip-link frame
    finger_joints: list = field(default_factory=list)
    _arm: Arm = None

    @property
    def arm(self):
        if self._arm is None:
            self._arm = Arm(self.urdf, self.tip_link)
        return self._arm

    def tip_pose(self, q):
        return self.T_ref_base @ self.arm.fk(q)

    def camera_pose(self, q=None, T_ref_tip=None):
        """Wrist camera pose from joint readings, or from a measured tip pose."""
        if self.T_tip_cam is None:
            raise ValueError('arm %s has no wrist camera mount' % self.name)
        if T_ref_tip is None:
            T_ref_tip = self.tip_pose(q)
        return T_ref_tip @ self.T_tip_cam

    def body_boxes(self, q, fingers=None, margin=0.015):
        extra = dict(zip(self.finger_joints, fingers or []))
        return self.arm.link_boxes(q, self.T_ref_base, extra, margin)


@dataclass
class Rig:
    reference_frame: str
    arms: dict                          # name -> ArmRig
    fixed_cameras: dict                 # name -> T_ref_cam
    up: tuple = (0.0, 0.0, 1.0)
    workspace_lo: tuple = None
    workspace_hi: tuple = None
    sources: dict = field(default_factory=dict)   # where each number came from

    def work_volume(self, below_base_fraction=0.4):
        """Axis-aligned box the arms can reach, for limiting fusion to the robot's own workspace.

        The declared workspace wins when set. Otherwise: every arm base, grown sideways and
        upward by that arm's reach (sum of its link offsets) and downward by a fraction of it.
        Built from the robot's design and mounting only; nothing about the scene.
        Returns (lo, hi, source).
        """
        if self.workspace_lo is not None and self.workspace_hi is not None:
            return np.array(self.workspace_lo, dtype=np.float64), np.array(self.workspace_hi, dtype=np.float64), 'declared workspace'
        up = np.asarray(self.up, dtype=np.float64)
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for a in self.arms.values():
            reach = float(sum(np.linalg.norm(j.origin[:3, 3]) for j in a.arm.chain))
            if a.T_tip_cam is not None:
                reach += float(np.linalg.norm(a.T_tip_cam[:3, 3]))
            base = a.T_ref_base[:3, 3]
            side = reach * (1 - np.abs(up))
            lo = np.minimum(lo, base - side - below_base_fraction * reach * np.abs(up))
            hi = np.maximum(hi, base + side + reach * np.abs(up))
        return lo, hi, 'arm bases grown by arm reach (robot design and mounting only)'

    def arm_of_camera(self, camera):
        for a in self.arms.values():
            if a.camera == camera:
                return a
        return None

    def to_json(self, relative_to=None):
        def path(p):
            p = Path(p)
            if relative_to is not None:
                try:
                    return str(p.resolve().relative_to(Path(relative_to).resolve()))
                except ValueError:
                    pass
            return str(p)
        return {'schema': 'zoetic.multiview-rig.v0', 'reference_frame': self.reference_frame, 'up': list(self.up),
                'workspace_lo_m': None if self.workspace_lo is None else list(self.workspace_lo),
                'workspace_hi_m': None if self.workspace_hi is None else list(self.workspace_hi),
                'arms': {n: {'urdf': path(a.urdf), 'tip_link': a.tip_link, 'T_ref_base': a.T_ref_base.tolist(),
                             'camera': a.camera,
                             'T_tip_cam': None if a.T_tip_cam is None else a.T_tip_cam.tolist(),
                             'finger_joints': list(a.finger_joints)} for n, a in self.arms.items()},
                'fixed_cameras': {n: T.tolist() for n, T in self.fixed_cameras.items()}, 'sources': self.sources}

    def save(self, path):
        path = Path(path)
        path.write_text(json.dumps(self.to_json(path.parent), indent=1) + '\n')

    @classmethod
    def load(cls, path):
        path = Path(path)
        d = json.loads(path.read_text())
        if d.get('schema') != 'zoetic.multiview-rig.v0':
            raise ValueError('not a rig file: %s' % path)
        arms = {}
        for n, a in d['arms'].items():
            urdf = Path(a['urdf'])
            if not urdf.is_absolute():
                urdf = path.parent / urdf
            arms[n] = ArmRig(name=n, urdf=str(urdf), tip_link=a['tip_link'], T_ref_base=np.array(a['T_ref_base']),
                             camera=a.get('camera', ''),
                             T_tip_cam=None if a.get('T_tip_cam') is None else np.array(a['T_tip_cam']),
                             finger_joints=a.get('finger_joints', []))
        return cls(reference_frame=d['reference_frame'], arms=arms,
                   fixed_cameras={n: np.array(T) for n, T in d['fixed_cameras'].items()}, up=tuple(d['up']),
                   workspace_lo=None if d.get('workspace_lo_m') is None else tuple(d['workspace_lo_m']),
                   workspace_hi=None if d.get('workspace_hi_m') is None else tuple(d['workspace_hi_m']),
                   sources=d.get('sources', {}))

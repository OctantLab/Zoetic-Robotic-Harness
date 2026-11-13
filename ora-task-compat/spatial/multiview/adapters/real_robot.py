"""Real-robot adapter: interfaces, a capture loop, and a reader for recorded folders.

STATUS: NOT VERIFIED ON A REAL ROBOT OR A REAL CAMERA. Only the folder
round trip (write a recording from simulated frames, read it back, fuse) is
tested. Unverified on hardware: RealSense colour/depth alignment, lens
distortion, depth scale, clock offsets between camera and joint readings,
hand-eye calibration quality, motion blur and settle time.

Recorded folder layout ("RealSense-style": 16-bit depth PNG aligned to colour,
depth scale in metres per unit, intrinsics named as in librealsense):

  <folder>/rig.json                           rig.Rig (arm bases, wrist mounts, fixed cameras)
  <folder>/robot/...                          the robot's own URDF and meshes named by rig.json
  <folder>/cameras/<name>/intrinsics.json     {"width","height","fx","fy","ppx","ppy",
                                               "model","coeffs","depth_scale_m"}
  <folder>/cameras/<name>/color/<t_ms>.png|jpg
  <folder>/cameras/<name>/depth/<t_ms>.png    uint16, aligned to colour; 0 = no measurement
  <folder>/joints.jsonl                       {"t_s", "arm", "q": [...], "fingers": [...]} per line
  <folder>/poses.jsonl          (optional)    {"t_s", "camera", "T_ref_cam": 4x4}; overrides kinematics
"""
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from ..frames import Frame
from ..rig import Rig


class FrameSource(Protocol):
    """Anything that can return the current frames of all its cameras."""
    def capture(self) -> list: ...


class ArmMover(Protocol):
    """Anything that can bring an arm to joint positions and say whether it arrived.
    It is responsible for its own collision screening and speed limits."""
    def move_joints(self, arm: str, joint_positions, timeout_s: float) -> bool: ...


def capture_views(mover, source, views, settle_s=0.5, timeout_s=20.0, sleep=None):
    """Visit planned views one by one and collect the frames taken at each.

    Works with any ArmMover / FrameSource (real or simulated). A view the mover
    cannot reach is skipped and reported; nothing is retried.
    """
    import time
    sleep = sleep or time.sleep
    frames, log = [], []
    for view in views:
        arrived = bool(mover.move_joints(view['arm'], view['joint_positions'], timeout_s))
        log.append({'view': view['index'], 'arm': view['arm'], 'arrived': arrived})
        if not arrived:
            continue
        sleep(settle_s)
        for f in source.capture():
            f.frame_id = 'view%d/%s' % (view['index'], f.frame_id)
            f.meta['planned_view'] = view['index']
            frames.append(f)
    return frames, log


# ------------------------------------------------------------------ recorded folders
def _stamp(path):
    return float(Path(path).stem) / 1000.0


def _read_depth_png(path, depth_scale_m):
    from PIL import Image
    with Image.open(path) as im:
        raw = np.asarray(im)
    if raw.dtype != np.uint16:
        raw = raw.astype(np.uint16)
    depth = raw.astype(np.float32) * np.float32(depth_scale_m)
    depth[raw == 0] = np.nan
    return depth


class RecordedFolderSource:
    """Frames from a recorded folder (layout in the module docstring)."""

    def __init__(self, folder, max_joint_gap_s=0.05):
        self.folder = Path(folder)
        self.rig = Rig.load(self.folder / 'rig.json')
        self.max_joint_gap_s = max_joint_gap_s
        self.joints, self.poses = {}, {}
        jp = self.folder / 'joints.jsonl'
        if jp.exists():
            for line in jp.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.joints.setdefault(r['arm'], []).append(r)
        pp = self.folder / 'poses.jsonl'
        if pp.exists():
            for line in pp.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.poses.setdefault(r['camera'], []).append(r)
        self.warnings = []

    def cameras(self):
        return sorted(d.name for d in (self.folder / 'cameras').iterdir() if d.is_dir())

    def stamps(self, camera):
        return sorted(_stamp(p) for p in (self.folder / 'cameras' / camera / 'depth').glob('*.png'))

    def _nearest(self, rows, t):
        if not rows:
            return None, np.inf
        i = int(np.argmin([abs(r['t_s'] - t) for r in rows]))
        return rows[i], abs(rows[i]['t_s'] - t)

    def frame(self, camera, t_s, robot_filter=True):
        d = self.folder / 'cameras' / camera
        intr = json.loads((d / 'intrinsics.json').read_text())
        if any(abs(float(c)) > 1e-9 for c in intr.get('coeffs', [])):
            self.warnings.append('%s: non-zero distortion coefficients are ignored (pinhole model only)' % camera)
        K = np.array([[intr['fx'], 0, intr['ppx']], [0, intr['fy'], intr['ppy']], [0, 0, 1.0]])
        name = '%d' % round(t_s * 1000)
        depth = _read_depth_png(d / 'depth' / (name + '.png'), intr['depth_scale_m'])
        rgb = None
        for ext in ('.png', '.jpg'):
            if (d / 'color' / (name + ext)).exists():
                from PIL import Image
                with Image.open(d / 'color' / (name + ext)) as im:
                    rgb = np.asarray(im.convert('RGB'))
        row, gap = self._nearest(self.poses.get(camera, []), t_s)
        arm_rig = self.rig.arm_of_camera(camera)
        if row is not None and gap <= self.max_joint_gap_s:
            T, source = np.array(row['T_ref_cam']), 'recorded camera pose'
        elif arm_rig is not None:
            jrow, jgap = self._nearest(self.joints.get(arm_rig.name, []), t_s)
            if jrow is None or jgap > self.max_joint_gap_s:
                raise ValueError('no joint reading within %.3f s of frame %s/%s' % (self.max_joint_gap_s, camera, name))
            T, source = arm_rig.camera_pose(q=jrow['q']), 'joint readings x URDF forward kinematics x hand-eye mount'
        elif camera in self.rig.fixed_cameras:
            T, source = self.rig.fixed_cameras[camera], 'rig fixed-camera pose'
        else:
            raise ValueError('no pose for camera %s' % camera)
        boxes = []
        if robot_filter:
            for arm_name, arm in self.rig.arms.items():
                jrow, jgap = self._nearest(self.joints.get(arm_name, []), t_s)
                if jrow is not None and jgap <= self.max_joint_gap_s:
                    boxes += arm.body_boxes(jrow['q'], jrow.get('fingers'))
        return Frame(frame_id='%s/%s' % (camera, name), camera=camera, depth_m=depth, K=K, T_base_cam=T, time_s=t_s,
                     rgb=rgb, pose_source=source, robot_boxes=boxes, meta={'folder': str(self.folder)})

    def capture(self):
        """All frames in the folder (every camera, every stamp)."""
        return [self.frame(c, t) for c in self.cameras() for t in self.stamps(c)]


def _link_or_copy(src, dst):
    """Hard-link robot design files where the file system allows it (no second copy), else copy."""
    import os
    import shutil
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    return dst


def export_recorded_folder(folder, frames, rig, joint_rows, depth_scale_m=0.001, color_ext='.png'):
    """Write frames in the recorded-folder layout (used for tests and to hand
    simulated captures to the same reader a real recording would use).
    Depth is quantised to `depth_scale_m` and capped at 65535 units."""
    from PIL import Image
    import shutil
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    robot_dir = folder / 'robot'
    for arm in rig.arms.values():
        src = Path(arm.urdf).parent
        if not (robot_dir / Path(arm.urdf).name).exists():
            shutil.copytree(src, robot_dir, dirs_exist_ok=True, copy_function=_link_or_copy)
        arm.urdf = str(robot_dir / Path(arm.urdf).name)
    rig.save(folder / 'rig.json')
    for f in frames:
        d = folder / 'cameras' / f.camera
        (d / 'color').mkdir(parents=True, exist_ok=True)
        (d / 'depth').mkdir(parents=True, exist_ok=True)
        w, h = f.size
        (d / 'intrinsics.json').write_text(json.dumps({
            'width': w, 'height': h, 'fx': float(f.K[0, 0]), 'fy': float(f.K[1, 1]), 'ppx': float(f.K[0, 2]),
            'ppy': float(f.K[1, 2]), 'model': 'none', 'coeffs': [0, 0, 0, 0, 0], 'depth_scale_m': depth_scale_m}) + '\n')
        name = '%d' % round(f.time_s * 1000)
        units = np.where(np.isfinite(f.depth_m) & (f.depth_m > 0), np.rint(f.depth_m / depth_scale_m), 0)
        Image.fromarray(np.clip(units, 0, 65535).astype(np.uint16)).save(d / 'depth' / (name + '.png'))
        if f.rgb is not None:
            Image.fromarray(f.rgb).save(d / 'color' / (name + color_ext))
    with open(folder / 'joints.jsonl', 'w') as out:
        for row in joint_rows:
            out.write(json.dumps(row) + '\n')

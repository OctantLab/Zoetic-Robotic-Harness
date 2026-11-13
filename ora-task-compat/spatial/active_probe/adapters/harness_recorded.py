"""Read a finished harness task run exactly as the model saw it: <run>/public/observations/*.

Only files under public/ are read here (RGB JPEG, depth NPZ, calibration, packet). Nothing from private-*.
The camera pose in calibration.json comes from the simulated renderer (no error); on a real robot the same
field would come from hand-eye calibration x forward kinematics, with error.
"""
import io, json, zipfile
from pathlib import Path
import numpy as np
from frames import CameraFrame

CAMERAS = ('head', 'left_wrist', 'right_wrist')


def read_depth(path):
    with zipfile.ZipFile(path) as z:
        return np.load(io.BytesIO(z.read('depth.npy')), allow_pickle=False)


def read_rgb(path):
    from PIL import Image                 # adapter-only dependency
    with Image.open(path) as im: return np.asarray(im.convert('RGB'))


def load_frame(obs_dir, camera, t=None, rgb=True):
    """One camera of one published observation directory (<public>/observations/<observation_id>)."""
    d = Path(obs_dir) / camera
    if not (d / 'depth.npz').is_file(): return None
    cal = json.loads((d / 'calibration.json').read_text())
    return CameraFrame(camera=camera, depth=read_depth(d / 'depth.npz'), K=np.asarray(cal['intrinsic_cv'], float),
                       rgb=read_rgb(d / 'rgb.jpg') if rgb and (d / 'rgb.jpg').is_file() else None,
                       T_world_cam=np.asarray(cal['cam2world_cv'], float), pose_source='simulated_renderer',
                       t=t, clock='simulation_seconds', frame_id=Path(obs_dir).name)


class RecordedRun:
    def __init__(self, run_dir):
        self.run = Path(run_dir); self.obs_root = self.run / 'public' / 'observations'
        packets = []
        for d in self.obs_root.iterdir():
            if d.is_dir() and (d / 'packet.json').is_file():
                p = json.loads((d / 'packet.json').read_text()); packets.append(p)
        self.packets = sorted(packets, key=lambda p: p['sequence'])
        self.by_id = {p['observation_id']: p for p in self.packets}

    def frame_ids(self): return [p['observation_id'] for p in self.packets]

    def frame(self, oid, camera, rgb=True):
        d = self.obs_root / oid / camera
        if not (d / 'depth.npz').is_file(): return None
        cal = json.loads((d / 'calibration.json').read_text()); p = self.by_id[oid]
        return CameraFrame(camera=camera, depth=read_depth(d / 'depth.npz'), K=np.asarray(cal['intrinsic_cv'], float),
                           rgb=read_rgb(d / 'rgb.jpg') if rgb and (d / 'rgb.jpg').is_file() else None,
                           T_world_cam=np.asarray(cal['cam2world_cv'], float), pose_source='simulated_renderer',
                           t=float(p['simulation_seconds']), clock='simulation_seconds', frame_id=oid)

    def frames(self, oid, cameras=CAMERAS): return {c: f for c in cameras if (f := self.frame(oid, c)) is not None}

    def imu(self, camera): return None            # the simulation publishes no IMU; see adapters/sim_imu.py for synthesis

    def robot_state(self, oid): return self.by_id[oid].get('proprioception', {})


def camera_static_mask(fa, fb, near_m=0.22, tol_m=0.0015):
    """Pixels that show something rigid with the camera (its own gripper, a held object): same depth in both
    shots although the camera moved, and close to the lens. A stand-in for a proper robot mask rendered from the URDF."""
    da, db = fa.depth, fb.depth
    ok = np.isfinite(da) & np.isfinite(db) & (da > 0) & (db > 0)
    m = ok & (np.abs(da - db) < tol_m) & (da < near_m)
    # grow by 3 pixels to cover mixed pixels at the silhouette
    g = m.copy()
    for _ in range(3):
        g[1:, :] |= g[:-1, :]; g[:-1, :] |= g[1:, :]; g[:, 1:] |= g[:, :-1]; g[:, :-1] |= g[:, 1:]
    return g

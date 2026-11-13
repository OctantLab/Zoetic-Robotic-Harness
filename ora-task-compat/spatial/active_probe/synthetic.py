"""Tiny ray-cast scene (table + boxes) for tests with known answers. NumPy only; no simulator."""
from dataclasses import dataclass, field
import numpy as np
from se3 import exp_so3, make_T, inv_T
from frames import CameraFrame


@dataclass
class Box:
    center: np.ndarray            # world, metres (centre of the box)
    size: np.ndarray              # full extents x, y, z
    yaw: float = 0.
    color: tuple = (200, 60, 60)
    R: np.ndarray = None          # full rotation overrides yaw

    def rot(self): return self.R if self.R is not None else exp_so3([0, 0, self.yaw])


@dataclass
class Scene:
    boxes: list = field(default_factory=list)
    table_half: tuple = (0.6, 0.45)
    table_z: float = 0.


def look_at(eye, target, up=(0., 0., 1.)):
    """T_world_cam for an OpenCV camera at `eye` looking at `target`."""
    eye = np.asarray(eye, float); z = np.asarray(target, float) - eye; z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    if np.linalg.norm(x) < 1e-6: x = np.array([1., 0, 0])
    x /= np.linalg.norm(x); y = np.cross(z, x)
    return make_T(np.c_[x, y, z], eye)


def intrinsics(width=640, height=480, fx=397.04):
    return np.array([[fx, 0, width / 2], [0, fx, height / 2], [0, 0, 1.]])


def _table_texture(x, y):
    g = 0.45 + 0.18 * np.sin(37 * x + 3 * np.sin(11 * y)) * np.cos(29 * y + 1.3) + 0.10 * np.sin(140 * x + 60 * y) + 0.08 * np.sin(83 * y - 51 * x)
    return np.clip(g, 0, 1)


def render(scene, T_world_cam, K=None, size=(480, 640), depth_noise=None, rng=None, camera='synthetic', t=None):
    """Depth (optical Z, float32 m) and RGB. depth_noise: dict(subpixel, baseline_m) -> sigma_z = z^2 * subpixel / (fx * baseline)."""
    K = intrinsics() if K is None else K
    h, w = size
    v, u = np.mgrid[0:h, 0:w]
    d_cam = np.dstack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((h, w))]).reshape(-1, 3)
    R, o = T_world_cam[:3, :3], T_world_cam[:3, 3]
    d = d_cam @ R.T
    best = np.full(h * w, np.inf); rgb = np.zeros((h * w, 3)); 
    # table
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (scene.table_z - o[2]) / d[:, 2]
    hit = o + s[:, None] * d
    ok = (s > 0) & (np.abs(hit[:, 0]) <= scene.table_half[0]) & (np.abs(hit[:, 1]) <= scene.table_half[1])
    best[ok] = s[ok]; g = _table_texture(hit[ok, 0], hit[ok, 1])
    rgb[ok] = np.c_[150 * g + 40, 95 * g + 25, 60 * g + 15]
    for b in scene.boxes:
        Rb = b.rot(); ol = (o - b.center) @ Rb; dl = d @ Rb; half = np.asarray(b.size, float) / 2
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (-half - ol) / dl; t2 = (half - ol) / dl
        tn = np.minimum(t1, t2); tf = np.maximum(t1, t2)
        tnear = np.nanmax(tn, 1); tfar = np.nanmin(tf, 1)
        okb = (tfar >= tnear) & (tnear > 0) & (tnear < best)
        axis = np.argmax(tn[okb], 1)
        shade = np.array([0.75, 0.9, 1.0])[axis]
        best[okb] = tnear[okb]; rgb[okb] = np.asarray(b.color, float)[None] * shade[:, None]
    z = np.where(np.isfinite(best), best, np.nan)          # ray parameter == optical Z because d_cam z = 1
    if depth_noise is not None:
        rng = rng or np.random.default_rng(0)
        sig = z * z * depth_noise['subpixel'] / (K[0, 0] * depth_noise['baseline_m'])
        z = z + rng.normal(0, 1, z.shape) * sig
        if depth_noise.get('dropout'): z[rng.random(z.shape) < depth_noise['dropout']] = np.nan
    return CameraFrame(camera=camera, depth=z.reshape(h, w).astype(np.float32), K=K, rgb=np.clip(rgb, 0, 255).reshape(h, w, 3).astype(np.uint8),
                       T_world_cam=np.array(T_world_cam, float), pose_source='synthetic_scene', t=t, clock='synthetic')


def demo_scene(rng=None):
    rng = rng or np.random.default_rng(1)
    cols = [(210, 60, 50), (60, 160, 70), (50, 90, 200), (220, 190, 40), (160, 60, 180), (240, 240, 240)]
    boxes = [Box(np.array([0.05, 0.02, 0.03]), np.array([0.06, 0.04, 0.06]), 0.3, cols[0]),
             Box(np.array([-0.12, 0.10, 0.02]), np.array([0.05, 0.05, 0.04]), -0.5, cols[1]),
             Box(np.array([0.18, -0.08, 0.045]), np.array([0.04, 0.08, 0.09]), 1.0, cols[2]),
             Box(np.array([-0.05, -0.14, 0.015]), np.array([0.09, 0.03, 0.03]), 0.1, cols[3]),
             Box(np.array([0.22, 0.15, 0.025]), np.array([0.05, 0.05, 0.05]), 0.7, cols[4])]
    return Scene(boxes)

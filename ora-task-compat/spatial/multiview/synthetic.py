"""A tiny ray caster and a depth-noise model, for tests and for stress checks.

The scene is a table top plus axis-aligned boxes with known sizes, so tests
can compare fused estimates with the numbers the scene was built from.
The noise model is an assumed stereo-depth model, not a measurement of any
particular camera.
"""
import numpy as np

from . import geometry as g
from .frames import Frame


def render(boxes, K, T_base_cam, size=(640, 480), table=None, background=(40, 40, 40)):
    """Depth (float32 optical Z, NaN where nothing is hit) and RGB of boxes.

    boxes: list of (lo, hi, rgb) axis-aligned in the base frame.
    table: optional (lo, hi, rgb) box used as the support surface.
    """
    w, h = size
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    dirs_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=np.float64)], axis=-1)
    R, o = T_base_cam[:3, :3], T_base_cam[:3, 3]
    d = dirs_cam.reshape(-1, 3) @ R.T                  # ray directions, z_cam component = 1
    best = np.full(len(d), np.inf)
    color = np.tile(np.array(background, dtype=np.uint8), (len(d), 1))
    for lo, hi, rgb in ([table] if table is not None else []) + list(boxes):
        lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
        with np.errstate(divide='ignore', invalid='ignore'):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=1)
        tf = np.nanmin(np.maximum(t1, t2), axis=1)
        hit = (tf >= tn) & (tn > 1e-6) & (tn < best)
        best[hit] = tn[hit]
        color[hit] = np.asarray(rgb, dtype=np.uint8)
    depth = np.where(np.isfinite(best), best, np.nan).astype(np.float32).reshape(h, w)   # t equals optical Z here
    return depth, color.reshape(h, w, 3)


def make_frame(frame_id, camera, boxes, K, T_base_cam, time_s=0.0, size=(640, 480), table=None):
    depth, rgb = render(boxes, K, T_base_cam, size, table)
    return Frame(frame_id=frame_id, camera=camera, depth_m=depth, K=K, T_base_cam=T_base_cam, time_s=time_s,
                 rgb=rgb, pose_source='synthetic')


def intrinsics(fx, size=(640, 480)):
    return np.array([[fx, 0, size[0] / 2], [0, fx, size[1] / 2], [0, 0, 1.0]])


def stereo_like_noise(depth, K, rng, baseline_m=0.05, subpixel=0.08, edge_hole_px=2, hole_fraction=0.01,
                      range_m=(0.07, 3.0), quantum_m=0.001):
    """Assumed active-stereo depth errors: noise growing with z squared, holes at
    depth edges and at random, a working range, and millimetre quantisation."""
    d = np.asarray(depth, dtype=np.float64).copy()
    sigma = d * d * subpixel / (K[0, 0] * baseline_m)
    d = d + rng.normal(size=d.shape) * sigma
    edge = ~g.valid_depth_mask(depth, 0.0, np.inf, 0.04) & np.isfinite(depth)
    grown = edge.copy()
    for _ in range(edge_hole_px):
        e = grown.copy()
        e[1:] |= grown[:-1]; e[:-1] |= grown[1:]; e[:, 1:] |= grown[:, :-1]; e[:, :-1] |= grown[:, 1:]
        grown = e
    d[grown] = np.nan
    d[rng.random(d.shape) < hole_fraction] = np.nan
    d[(d < range_m[0]) | (d > range_m[1])] = np.nan
    d = np.round(d / quantum_m) * quantum_m
    return d.astype(np.float32)


def pose_error(T, rng, position_sigma_m, rotation_sigma_rad):
    """A camera pose with a small random rigid error, to mimic hand-eye / kinematic error."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.normal() * rotation_sigma_rad
    Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    dR = np.eye(3) + np.sin(angle) * Kx + (1 - np.cos(angle)) * (Kx @ Kx)
    out = T.copy()
    out[:3, :3] = dR @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + rng.normal(size=3) * position_sigma_m
    return out

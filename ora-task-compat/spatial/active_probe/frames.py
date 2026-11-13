"""Shared data structures (see collab/notes/20261113-spatial-公共约定.md).

World frame: the cell frame the robot reports poses in, z up, metres.  Camera frame: OpenCV optical
(x right, y down, z forward).  T_world_cam maps camera points to world.  Depth: float32 metres along the
optical axis (distance to image plane); NaN / Inf / <= 0 are invalid.  Every value derived from sensors is an
estimate and carries its source label.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class CameraFrame:
    camera: str                       # 'head' | 'left_wrist' | 'right_wrist' | any name
    depth: np.ndarray                 # (H, W) float32 metres
    K: np.ndarray                     # (3, 3) pixel intrinsics
    rgb: np.ndarray = None            # (H, W, 3) uint8 or None
    T_world_cam: np.ndarray = None    # (4, 4) or None when the pose is unknown
    pose_source: str = 'unknown'      # 'simulated_renderer' | 'fk_plus_handeye' | 'fixed_mount_calibration' | 'estimated' | 'unknown'
    t: float = None                   # seconds on `clock`
    clock: str = 'unknown'            # 'simulation_seconds' | 'device_ms/1000' | 'unix'
    frame_id: str = ''
    self_mask: np.ndarray = None      # (H, W) bool, True where the pixel shows the robot itself / something rigid with the camera
    max_range_m: float = None         # depth beyond this is ignored (set from the measured depth noise)

    def valid(self):
        d = self.depth
        m = np.isfinite(d) & (d > 0)
        if self.self_mask is not None: m &= ~self.self_mask
        if self.max_range_m is not None: m &= np.nan_to_num(d, nan=np.inf) <= self.max_range_m
        return m

    def points_cam(self, step=1, mask=None):
        """Back-project. Returns (points (N,3) in camera frame, pixel indices (N,2) as (v,u))."""
        d = self.depth[::step, ::step]
        v, u = np.mgrid[0:self.depth.shape[0]:step, 0:self.depth.shape[1]:step]
        m = self.valid()[::step, ::step]
        if mask is not None: m = m & mask[::step, ::step]
        z = d[m]; uu = u[m]; vv = v[m]
        K = self.K
        x = (uu - K[0, 2]) / K[0, 0] * z; y = (vv - K[1, 2]) / K[1, 1] * z
        return np.c_[x, y, z].astype(float), np.c_[vv, uu]

    def points_world(self, step=1, mask=None):
        if self.T_world_cam is None: raise ValueError('camera pose unknown')
        P, px = self.points_cam(step, mask)
        return P @ self.T_world_cam[:3, :3].T + self.T_world_cam[:3, 3], px

    def project(self, P_cam):
        """Camera-frame points -> (u, v, z). No bounds check."""
        z = P_cam[:, 2]; zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        u = self.K[0, 0] * P_cam[:, 0] / zs + self.K[0, 2]; v = self.K[1, 1] * P_cam[:, 1] / zs + self.K[1, 2]
        return u, v, z


@dataclass
class ImuSeries:
    """Raw IMU samples in the IMU sensor frame. gyro rad/s, accel m/s^2 (specific force: reads +g upward at rest).

    Accel and gyro may have different rates and timestamps (as on RealSense devices); both are kept separately.
    T_cam_imu maps IMU-frame vectors/points to the camera optical frame.
    """
    t_gyro: np.ndarray
    gyro: np.ndarray
    t_accel: np.ndarray
    accel: np.ndarray
    T_cam_imu: np.ndarray = field(default_factory=lambda: np.eye(4))
    source: str = 'unknown'           # 'device' | 'synthetic(<noise model id>)'
    clock: str = 'unknown'

    def window(self, t0, t1):
        g = (self.t_gyro >= t0) & (self.t_gyro <= t1); a = (self.t_accel >= t0) & (self.t_accel <= t1)
        return ImuSeries(self.t_gyro[g], self.gyro[g], self.t_accel[a], self.accel[a], self.T_cam_imu, self.source, self.clock)


@dataclass
class Blob:
    """A cluster of sensor-derived points believed to be one object. An estimate, never an object identity."""
    blob_id: str
    points_world: np.ndarray          # (N, 3)
    source: str = 'depth_cluster'     # how it was made
    label: str = None                 # optional, model- or tool-estimated

    @property
    def centroid(self): return self.points_world.mean(0)

    def bounds(self): return self.points_world.min(0), self.points_world.max(0)


@dataclass
class TablePlane:
    """n . p + d = 0 with unit normal n pointing away from the table (up). Estimated from depth."""
    n: np.ndarray
    d: float
    inlier_rms_m: float = None
    source: str = 'depth_ransac'

    def height(self, P): return np.asarray(P, float) @ self.n + self.d

"""Shared data structures for multi-view capture and fusion.

Pure Python + NumPy. Nothing here imports a simulator, the harness or a robot SDK,
so the same structures carry frames from Isaac Sim and from a real camera.

Conventions (see collab/notes/20261113-spatial-公共约定.md):
  * lengths in metres, angles in radians, time in seconds;
  * the reference frame is the robot base frame the caller declares ("base").
    In the current harness that is the frame the tools call "world"
    (episode-local); on a real robot it is the arm base or a rig frame;
  * camera frames use the OpenCV optical convention: +x right, +y down,
    +z forward along the optical axis;
  * T_base_cam is the 4x4 pose of the camera in the base frame
    (it maps camera coordinates to base coordinates);
  * depth is float32 optical-Z ("distance to image plane") in metres;
    NaN, inf and values <= 0 mean "no measurement".
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Frame:
    """One RGB-D image with everything needed to place it in the base frame."""
    frame_id: str                      # unique within one fusion call
    camera: str                        # e.g. 'head', 'left_wrist'
    depth_m: np.ndarray                # (H, W) float32
    K: np.ndarray                      # (3, 3) pinhole intrinsics, pixels
    T_base_cam: np.ndarray             # (4, 4)
    time_s: float                      # capture time on the caller's clock
    rgb: Optional[np.ndarray] = None   # (H, W, 3) uint8, or None
    pose_source: str = 'unspecified'   # how T_base_cam was obtained
    #: Optional robot-body boxes valid at this frame's time, used to drop
    #: points that belong to the robot itself: list of (T_base_box, lo, hi).
    robot_boxes: list = field(default_factory=list)
    #: Free-form provenance (observation id, file paths, hashes).
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.depth_m = np.asarray(self.depth_m)
        self.K = np.asarray(self.K, dtype=np.float64)
        self.T_base_cam = np.asarray(self.T_base_cam, dtype=np.float64)
        if self.depth_m.ndim != 2:
            raise ValueError('depth must be (H, W)')
        if self.K.shape != (3, 3) or self.T_base_cam.shape != (4, 4):
            raise ValueError('K must be 3x3 and T_base_cam 4x4')
        if self.rgb is not None:
            self.rgb = np.asarray(self.rgb)
            if self.rgb.shape[:2] != self.depth_m.shape or self.rgb.shape[2] != 3:
                raise ValueError('rgb must be (H, W, 3) aligned with depth')

    @property
    def size(self):
        h, w = self.depth_m.shape
        return w, h


@dataclass
class Plane:
    """Support plane n·p = d in the base frame, n pointing away from the support."""
    normal: np.ndarray
    offset: float
    inliers: int
    inlier_fraction: float
    spread_m: float                    # RMS distance of inliers to the plane
    extent_lo: np.ndarray              # axis-aligned bounds of inlier points
    extent_hi: np.ndarray
    method: str = ''

    def height(self, points):
        return np.asarray(points) @ self.normal - self.offset

    def as_dict(self):
        return {'kind': 'depth_estimate', 'normal': [round(float(v), 6) for v in self.normal],
                'offset_m': round(float(self.offset), 5), 'inliers': int(self.inliers),
                'inlier_fraction': round(float(self.inlier_fraction), 4),
                'spread_m': round(float(self.spread_m), 5),
                'extent_lo_m': [round(float(v), 4) for v in self.extent_lo],
                'extent_hi_m': [round(float(v), 4) for v in self.extent_hi], 'method': self.method}


@dataclass
class Blob:
    """A connected lump of fused points standing on the support plane.

    A blob is a geometric estimate from depth, not an identified object:
    two touching objects are one blob and one object split by occlusion can
    be two.
    """
    blob_id: int
    centroid: np.ndarray               # mean of fused surface points
    box_lo: np.ndarray                 # axis-aligned box in the base frame
    box_hi: np.ndarray
    height_m: float                    # top of the blob above the plane
    footprint_yaw: float               # principal axis of the footprint, about the plane normal
    footprint_size: np.ndarray         # (long, short) extents along the principal axes
    voxels: int
    mean_rgb: Optional[np.ndarray]
    views: dict                        # frame_id -> {'camera', 'status', 'voxels'}
    viewpoints: int                    # distinct directions the blob was seen from
    cross_view_residual_m: Optional[float]   # median |depth disagreement| between views; None if one view
    confidence: float
    notes: list = field(default_factory=list)

    def as_dict(self):
        r = lambda a, n=4: [round(float(v), n) for v in a]
        return {'id': int(self.blob_id), 'kind': 'depth_estimate', 'centroid_m': r(self.centroid),
                'box_lo_m': r(self.box_lo), 'box_hi_m': r(self.box_hi),
                'size_m': r(self.box_hi - self.box_lo), 'height_above_plane_m': round(float(self.height_m), 4),
                'footprint_yaw_rad': round(float(self.footprint_yaw), 3),
                'footprint_long_short_m': r(self.footprint_size),
                'voxels': int(self.voxels),
                'mean_rgb': None if self.mean_rgb is None else [int(v) for v in self.mean_rgb],
                'views': self.views,
                'seen_by': sorted(k for k, v in self.views.items() if v['status'] == 'seen'),
                'distinct_viewpoints': int(self.viewpoints),
                'cross_view_residual_m': None if self.cross_view_residual_m is None
                else round(float(self.cross_view_residual_m), 4),
                'confidence': round(float(self.confidence), 3), 'notes': list(self.notes)}


@dataclass
class FusionResult:
    points: np.ndarray                 # (N, 3) fused voxel centres of mass, base frame
    colors: Optional[np.ndarray]       # (N, 3) uint8
    view_mask: np.ndarray              # (N,) uint32 bit i set when frame i observed the voxel
    plane: Optional[Plane]
    blobs: list
    frames: list                       # per-frame summary dicts, in input order
    params: dict
    warnings: list
    blob_of_point: Optional[np.ndarray] = None   # (N,) blob id or -1
    used_frames: Optional[list] = None           # input frames with any plane-alignment correction applied

    def summary(self):
        return {'schema': 'zoetic.multiview-fusion.v0',
                'claim_boundary': 'estimates from this capture only; blobs are geometric lumps, not identified objects',
                'frames': self.frames, 'plane': None if self.plane is None else self.plane.as_dict(),
                'blobs': [b.as_dict() for b in self.blobs], 'fused_points': int(len(self.points)),
                'params': self.params, 'warnings': self.warnings}

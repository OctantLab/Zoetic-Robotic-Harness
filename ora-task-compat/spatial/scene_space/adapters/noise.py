"""Degrade recorded frames the way a real depth camera would, to probe robustness offline.

This is NOT a validation on real data: it only shows how the scene space behaves when
simulated depth is given noise, dropouts and a camera pose error of stated size.
Noise model: sigma(z) = sigma_at_1m * z^2 (stereo depth), independent per pixel.
"""
from __future__ import annotations

import numpy as np


class NoisyAdapter:
    def __init__(self, inner, sigma_at_1m=0.002, dropout=0.02, pose_error_m=0.0, seed=0):
        self.inner, self.sigma, self.dropout, self.pose_error = inner, sigma_at_1m, dropout, pose_error_m
        self.rng = np.random.default_rng(seed)
        self._offsets = {}
        for name in ("public", "root"):
            if hasattr(inner, name):
                setattr(self, name, getattr(inner, name))

    def kinematics(self, *a, **k):
        return self.inner.kinematics(*a, **k)

    def n_events(self):
        return self.inner.n_events()

    def events(self, limit=None):
        for ev in self.inner.events(limit=limit):
            for f in ev.snapshot.frames:
                d = f.depth_m.astype(np.float64)
                d = d + self.rng.normal(0, 1, d.shape) * self.sigma * d * d
                d[self.rng.random(d.shape) < self.dropout] = np.nan
                f.depth_m = d.astype(np.float32)
                f.depth_sigma_m = self.sigma
                if self.pose_error:
                    if f.camera not in self._offsets:      # a fixed calibration error per camera
                        v = self.rng.normal(0, 1, 3)
                        self._offsets[f.camera] = v / np.linalg.norm(v) * self.pose_error
                    T = f.T_world_cam.copy()
                    T[:3, 3] += self._offsets[f.camera]
                    f.T_world_cam = T
                    f.pose_sigma_m = self.pose_error
            yield ev

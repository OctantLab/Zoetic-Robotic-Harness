"""Robot-only conservative narrow screening for non-adjacent B601 links.

The coarse AABB spheres overlap at the valid home pose, so link3/link5 could
not simply be removed from their exemption list. Instead, use each source
collision mesh's convex hull and look for a separating face-normal axis.
A positive gap proves separation along that axis; a nonpositive result is a
conservative refusal, NOT a measurement of actual PhysX penetration. Omitting
edge-cross axes can reject a clear pose, but cannot certify overlapping hulls
as clear. No scene geometry or private simulator state enters this screen.
"""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from ora.environment.controllers.joint_path_clearance import SphereSelfCollisionModel


class B601SelfCollisionModel(SphereSelfCollisionModel):
    def configure_source_mesh_guard(self, urdf_text):
        tree = ET.fromstring(urdf_text)
        hulls = {}
        for name in ('link3', 'link5'):
            points = []
            for collision in tree.findall(f"link[@name='{name}']/collision"):
                mesh = collision.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('B601 source guard requires collision meshes')
                raw = Path(mesh.get('filename')).read_bytes()
                count = int.from_bytes(raw[80:84], 'little')
                if len(raw) != 84 + count * 50:
                    raise ValueError('expected binary source STL')
                dtype = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
                v = np.frombuffer(raw, dtype=dtype, offset=84)['v'].reshape(-1, 3).astype(float)
                v *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                origin = collision.find('origin')
                if origin is not None:
                    v = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).apply(v)
                    v += np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                points.append(v)
            points = np.unique(np.concatenate(points), axis=0)
            hull = ConvexHull(points)
            normals = np.unique(np.round(hull.equations[:, :3], 8), axis=0)
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            hulls[name] = (points[hull.vertices], normals)
        self._b601_guard_hulls = hulls
        return self

    @lru_cache(maxsize=32768)
    def _mesh_gap(self, angles):
        frames = self._link_frames(angles)
        # Express both hulls in link3 coordinates: its translation/rotation
        # cannot change self-clearance, and this keeps numbers small.
        inv = np.linalg.inv(frames['link3'])
        vertices, axes = [], []
        for name, (local, normals) in self._b601_guard_hulls.items():
            transform = inv @ frames[name]
            vertices.append(local @ transform[:3, :3].T + transform[:3, 3])
            axes.append(normals @ transform[:3, :3].T)
        axes = np.concatenate(axes)
        a, b = (vertices[i] @ axes.T for i in (0, 1))
        return float(max(np.max(a.min(0)-b.max(0)), np.max(b.min(0)-a.max(0))))

    def clearance(self, joints):
        gap, pair = super().clearance(joints)
        narrow = self._mesh_gap(tuple(float(v) for v in joints))
        # 0.5mm planning margin, independent of PhysX contact offsets.
        narrow -= .0005
        return (narrow, ('link3', 'link5')) if narrow < gap else (gap, pair)

    def straight_path(self, start, end, **kwargs):
        # A closer sampling interval than the upstream X5 self screen. This
        # is still a discrete screen, not continuous-collision certification.
        kwargs.setdefault('max_step_rad', .02)
        result = super().straight_path(start, end, **kwargs)
        result['claim_boundary'] = (
            'B601 source robot spheres plus link3/link5 convex-hull face-axis '
            'guard sampled along straight joint interpolation; finger spheres '
            'are frozen open; not scene, held-object or continuous mesh proof')
        return result

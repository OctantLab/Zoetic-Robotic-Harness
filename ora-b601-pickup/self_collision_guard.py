"""Robot-only conservative narrow screening for non-adjacent B601 links.

The coarse AABB spheres overlap at valid poses (including link3/link5 at home and
link2/link5 in reach poses). Use a two-stage sphere broadphase plus exact
hppfcl.BVHModelOBBRSS STL triangle narrowphase when spheres come within
NARROW_TRIGGER_M (5 mm), and exact STL BVHMesh distance for link3/link5.
When hppfcl is unavailable, a face-normal separating-axis convex-hull fallback
remains for link3/link5. No scene geometry or private simulator state enters
this screen.
"""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from ora.environment.controllers.joint_path_clearance import SphereSelfCollisionModel


#: v0.4: link pairs whose bounding spheres are farther apart than this are not evaluated, and clearances are reported
#: as at most this value. Every decision threshold (0 for self, the inter-arm minimum) is below it, so admission is unchanged;
#: only the reported number saturates. Saves most of the inter-arm sweep when the arms are apart.
CLEARANCE_CAP_M = .03
#: Sphere distance below which the two-stage guard triggers exact STL BVHModelOBBRSS narrowphase refinement.
NARROW_TRIGGER_M = .005
_BVH_CACHE = {}
#: Exact link3/link5 hull distance below which the screen refuses (negative = required positive gap).
#: v0.4.0 allowed 1 mm of model penetration because joint states from the Codex direct-control runs reach -1.08 mm on the
#: manufacturer hulls. Those were states pressed into contact: in the v0.4.1/0.4.2 batches every line move planned through
#: 0 ... -0.6 mm stalled physically at about -0.3 mm with 700-1900 N on the link3/link5 pair (20+ stalls in 18 runs).
#: The gap depends on joint4 and joint5 only; streamed tracking is within about 0.02 rad, worth roughly 0.35 mm here.
#: v0.4.3 to v0.4.44 therefore refused below a positive gap of 0.5 mm (-.0005).
#: v0.4.45 (user 2026-11-17: "这个太保守了，请放宽条件，如果真的碰撞，模型也会知晓的"): the margin is taken away; the screen
#: refuses when the two hulls touch (distance below 0). In the nine model runs of batch space3-r2 all 38 same-arm refusals
#: were this pair and 29 of them were hulls still 0 to 0.5 mm apart. What is given up: with tracking worth about 0.35 mm
#: a move admitted at a gap near 0 can press the pair together; the model then gets controller_stalled (no pair is named
#: there). ELBOW_HULL_MARGIN_BEFORE_V0445_M keeps the old value for the record and for the bench.
ELBOW_HULL_ALLOWANCE_M = 0.
ELBOW_HULL_MARGIN_BEFORE_V0445_M = -.0005
#: The face-axis fallback (hpp-fcl not importable) under-estimates the gap by up to 1.5 mm; it keeps its 0.5 mm margin.
FALLBACK_MARGIN_M = .0005
#: v0.4.5: a start that is already inside the model boundary (arm resting against itself after a stall) may only leave it:
#: no sample deeper than the start by more than this, clear again within ESCAPE_RAD of joint travel, and clear from there on.
#: v0.4.0-0.4.4 accepted any path that stayed within 1 mm of the boundary, which let the arm slide along the contact
#: (bench calibration-a37a34c1: 830 N on link3/link5 during a planned 'clear' forearm roll that started in contact).
START_TOLERANCE_M = .0001
ESCAPE_RAD = .16


def _load_stl_triangles(path):
    """Load binary or ASCII STL triangles as a (N, 3, 3) float64 numpy array."""
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        count = int.from_bytes(raw[80:84], 'little')
        if len(raw) == 84 + count * 50:
            dtype = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
            return np.frombuffer(raw, dtype=dtype, offset=84)['v'].astype(np.float64)
    text = raw.decode('utf-8', errors='replace')
    verts = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped[:6].lower() == 'vertex':
            parts = stripped.split()
            if len(parts) >= 4 and parts[0].lower() == 'vertex':
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
    if not verts or len(verts) % 3 != 0:
        raise ValueError(f'expected binary or ASCII STL triangles in {path}')
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def _transformed_stl_triangles(filename, scale, xyz, rpy):
    tris = _load_stl_triangles(filename)
    if scale is not None:
        tris = tris * np.asarray(scale, dtype=np.float64)
    if rpy is not None:
        rot = Rotation.from_euler('xyz', rpy)
        tris = rot.apply(tris.reshape(-1, 3)).reshape(-1, 3, 3)
    if xyz is not None:
        tris = tris + np.asarray(xyz, dtype=np.float64)
    return tris


class B601SelfCollisionModel(SphereSelfCollisionModel):
    def configure_source_mesh_guard(self, urdf_text):
        tree = ET.fromstring(urdf_text)
        specs = {}
        for link_el in tree.findall('link'):
            lname = link_el.get('name')
            if not lname:
                continue
            link_specs = []
            for collision in link_el.findall('collision'):
                mesh = collision.find('geometry/mesh')
                if mesh is None:
                    if lname in ('link3', 'link5'):
                        raise ValueError('B601 source guard requires collision meshes')
                    continue
                fn = mesh.get('filename')
                if not fn:
                    continue
                scale = tuple(float(v) for v in np.fromstring(mesh.get('scale', '1 1 1'), sep=' '))
                origin = collision.find('origin')
                if origin is not None:
                    rpy = tuple(float(v) for v in np.fromstring(origin.get('rpy', '0 0 0'), sep=' '))
                    xyz = tuple(float(v) for v in np.fromstring(origin.get('xyz', '0 0 0'), sep=' '))
                else:
                    rpy = (0.0, 0.0, 0.0)
                    xyz = (0.0, 0.0, 0.0)
                link_specs.append((fn, scale, xyz, rpy))
            if link_specs:
                specs[lname] = tuple(link_specs)
        for req_name in ('link3', 'link5'):
            if req_name not in specs:
                raise ValueError('B601 source guard requires collision meshes')
        self._b601_mesh_specs = specs
        hulls = {}
        for name in ('link3', 'link5'):
            points = [
                _transformed_stl_triangles(fn, scale, xyz, rpy).reshape(-1, 3)
                for fn, scale, xyz, rpy in specs[name]
            ]
            points = np.unique(np.concatenate(points), axis=0)
            hull = ConvexHull(points)
            normals = np.unique(np.round(hull.equations[:, :3], 8), axis=0)
            normals /= np.linalg.norm(normals, axis=1)[:, None]
            hulls[name] = (points[hull.vertices], normals)
        self._b601_guard_hulls = hulls
        self._b601_fcl = None
        self._b601_exact_hulls = None
        self._b601_bvh_cache = {}
        try:
            import hppfcl
            self._b601_fcl = hppfcl
            creq = hppfcl.CollisionRequest()
            creq.enable_contact = True
            creq.num_max_contacts = 8
            self._b601_creq = creq
            self._b601_dreq = hppfcl.DistanceRequest()
            self._b601_exact_hulls = True
        except Exception as exc:  # the face-axis bound stays as the fallback
            self._b601_exact_error = repr(exc)
        return self

    def _get_bvh(self, link_name):
        fcl = getattr(self, '_b601_fcl', None)
        if fcl is None:
            return None
        cache = getattr(self, '_b601_bvh_cache', None)
        if cache is not None and link_name in cache:
            return cache[link_name]
        specs = (getattr(self, '_b601_mesh_specs', None) or {}).get(link_name)
        if not specs:
            if cache is not None:
                cache[link_name] = None
            return None
        key_parts = []
        for fn, scale, xyz, rpy in specs:
            p = Path(fn).resolve()
            if not p.is_file():
                if cache is not None:
                    cache[link_name] = None
                return None
            st = p.stat()
            key_parts.append((str(p), st.st_mtime_ns, st.st_size, scale, xyz, rpy))
        cache_key = tuple(key_parts)
        bvh = _BVH_CACHE.get(cache_key)
        if bvh is None:
            tris = np.concatenate([
                _transformed_stl_triangles(fn, scale, xyz, rpy)
                for fn, scale, xyz, rpy in specs
            ], axis=0)
            flat = tris.reshape(-1, 3)
            verts_vec = fcl.StdVec_Vec3f()
            verts_vec.extend(list(flat))
            tris_vec = fcl.StdVec_Triangle()
            n_tris = len(tris)
            tris_vec.extend([fcl.Triangle(3 * i, 3 * i + 1, 3 * i + 2) for i in range(n_tris)])
            bvh = fcl.BVHModelOBBRSS()
            bvh.beginModel(n_tris, len(flat))
            bvh.addSubModel(verts_vec, tris_vec)
            bvh.endModel()
            _BVH_CACHE[cache_key] = bvh
        if cache is not None:
            cache[link_name] = bvh
        return bvh

    def _bvh_pair_gap(self, frames, a, b):
        fcl = self._b601_fcl
        bvh_a, bvh_b = self._get_bvh(a), self._get_bvh(b)
        fa, fb = frames[a], frames[b]
        tfa = fcl.Transform3f(np.ascontiguousarray(fa[:3, :3]), np.ascontiguousarray(fa[:3, 3]))
        tfb = fcl.Transform3f(np.ascontiguousarray(fb[:3, :3]), np.ascontiguousarray(fb[:3, 3]))
        cres = fcl.CollisionResult()
        if fcl.collide(bvh_a, tfa, bvh_b, tfb, self._b601_creq, cres) > 0:
            pens = [cres.getContact(i).penetration_depth for i in range(cres.numContacts())]
            max_pen = max((float(p) for p in pens), default=0.0)
            return -max_pen if max_pen > 0.0 else -1e-6
        dres = fcl.DistanceResult()
        return float(fcl.distance(bvh_a, tfa, bvh_b, tfb, self._b601_dreq, dres))

    @lru_cache(maxsize=32768)
    def _mesh_gap(self, angles):
        frames = self._link_frames(angles)
        if getattr(self, '_b601_fcl', None) is not None and self._get_bvh('link3') is not None and self._get_bvh('link5') is not None:
            return self._bvh_pair_gap(frames, 'link3', 'link5')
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

    def _sphere_clearance(self, joints):
        """Two-stage broadphase (spheres) -> narrowphase (exact STL BVHModelOBBRSS when < 5 mm)."""
        bounds = getattr(self, '_b601_bounds', None)
        if bounds is None:
            bounds = {}
            for link, (centers, radii) in self._spheres.items():
                mid = centers.mean(0) if len(centers) else np.zeros(3)
                bounds[link] = (mid, float((np.linalg.norm(centers - mid, axis=1) + radii).max()) if len(centers) else 0.)
            self._b601_bounds = bounds
        frames = self._link_frames(joints)
        mids = {link: frames[link][:3, :3] @ mid + frames[link][:3, 3] for link, (mid, _) in bounds.items()}
        order = sorted((float(np.linalg.norm(mids[a] - mids[b])) - bounds[a][1] - bounds[b][1], a, b) for a, b in self.pairs)
        worst, pair, world = np.inf, self.pairs[0], {}
        def placed(link):
            if link not in world:
                centers, radii = self._spheres[link]; frame = frames[link]
                world[link] = (centers @ frame[:3, :3].T + frame[:3, 3], radii)
            return world[link]
        for lower, a, b in order:
            if lower >= min(worst, CLEARANCE_CAP_M): break
            (ca, ra), (cb, rb) = placed(a), placed(b)
            value = float((np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=-1) - ra[:, None] - rb[None, :]).min())
            if value < NARROW_TRIGGER_M and value < worst and self._get_bvh(a) is not None and self._get_bvh(b) is not None:
                value = self._bvh_pair_gap(frames, a, b)
            if value < worst: worst, pair = value, (a, b)
        return min(worst, CLEARANCE_CAP_M), pair

    def clearance(self, joints):
        gap, pair = self._sphere_clearance(joints)
        narrow = self._mesh_gap(tuple(float(v) for v in joints))
        # v0.4.45: no planning margin on the exact hull/mesh distance (see ELBOW_HULL_ALLOWANCE_M; 0.5 mm in v0.4.3 to v0.4.44).
        # The face-axis fallback keeps its 0.5 mm margin.
        if getattr(self, '_b601_exact_hulls', None) is None: narrow -= FALLBACK_MARGIN_M
        else: narrow += ELBOW_HULL_ALLOWANCE_M
        return (narrow, ('link3', 'link5')) if narrow < gap else (gap, pair)

    def straight_path(self, start, end, **kwargs):
        # A closer sampling interval than the upstream X5 self screen. This
        # is still a discrete screen, not continuous-collision certification.
        kwargs.setdefault('max_step_rad', .02)
        result = super().straight_path(start, end, **kwargs)
        # A start already at the model boundary (elbow nearly touching) must be able to move away or along it: tracking
        # noise of a few 0.01 mm otherwise blocks every move, including the way back.
        if self._hull_clearance(start) < 0:
            # Resting against itself (link3/link5): upstream accepts any path that does not get deeper, which lets the arm
            # slide along the contact. Only a path that leaves the contact is admitted.
            if not self._leaves_contact(start, end):
                result.update(status='self_collision', limiting_pair=['link3', 'link5'],
                              contact_start_rule='start rests on the link3/link5 contact; the path must leave it, not follow it')
            elif result.get('status') == 'self_collision' and list(result.get('limiting_pair') or []) == ['link3', 'link5']:
                result['status'] = 'clear'; result['boundary_tolerance_applied'] = True
        result['claim_boundary'] = (
            'B601 two-stage sphere broadphase with hppfcl BVHModelOBBRSS exact STL '
            'narrowphase (<5 mm) plus link3/link5 exact STL mesh guard sampled along '
            'straight joint interpolation; finger spheres are frozen open; not scene, '
            'held-object or continuous mesh proof')
        return result


from ora.environment.controllers.joint_path_clearance import InterArmSphereScreen


def _hull_clearance(self, joints):
    gap = self._mesh_gap(tuple(float(v) for v in joints))
    return gap + ELBOW_HULL_ALLOWANCE_M if getattr(self, '_b601_exact_hulls', None) is not None else gap - FALLBACK_MARGIN_M


def _leaves_contact(self, start, end, step=.02):
    a, b = np.asarray(start, float), np.asarray(end, float)
    first = self._hull_clearance(a)
    span = float(np.max(np.abs(b - a))) if a.size else 0.
    n = int(max(1, np.ceil(span / step))); free_from = None
    for i in range(1, n + 1):
        gap = self._hull_clearance(a + (b - a) * i / n)
        if gap < first - START_TOLERANCE_M: return False
        if gap >= 0:
            if free_from is None: free_from = i
        elif free_from is not None: return False   # touched again after getting free
    if free_from is None: return span <= ESCAPE_RAD and self._hull_clearance(b) > first   # short move that only eases the contact
    return free_from * span / n <= ESCAPE_RAD


B601SelfCollisionModel._hull_clearance = _hull_clearance
B601SelfCollisionModel._leaves_contact = _leaves_contact


class B601InterArmScreen(InterArmSphereScreen):
    """Upstream inter-arm screen with the same link-bounding-sphere pruning; identical minimum."""

    def _placed(self, arm, joints):
        model = self._models[arm]; base = self._bases[arm]; frames = model._link_frames(joints); out = []
        for link, (centers, _) in model._spheres.items():
            frame = base @ frames[link]; world = centers @ frame[:3, :3].T + frame[:3, 3]
            radii = model._raw_radii[link] + self._buffers[arm]
            mid = world.mean(0); out.append((link, world, radii, mid, float((np.linalg.norm(world - mid, axis=1) + radii).max())))
        return out

    def clearance(self, joints):
        first, second = self.arms
        a, b = self._placed(first, joints[first]), self._placed(second, joints[second])
        order = sorted(((float(np.linalg.norm(x[3] - y[3])) - x[4] - y[4], i, j) for i, x in enumerate(a) for j, y in enumerate(b)))
        worst, links = np.inf, {first: a[0][0], second: b[0][0]}
        cap = max(CLEARANCE_CAP_M, float(self.minimum_clearance_m) + .01)
        for lower, i, j in order:
            if lower >= min(worst, cap): break
            x, y = a[i], b[j]
            value = float((np.linalg.norm(x[1][:, None, :] - y[1][None, :, :], axis=-1) - x[2][:, None] - y[2][None, :]).min())
            if value < worst: worst, links = value, {first: x[0], second: y[0]}
        return min(worst, cap), links

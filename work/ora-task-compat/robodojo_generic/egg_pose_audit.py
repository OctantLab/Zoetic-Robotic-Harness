"""M11 host-private post-step egg and finger geometry, metre poses and millimetre meshes."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation



def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _rigid_world(stage, path):
    from pxr import UsdGeom
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
    axes = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=1)[:, None]
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6) or np.linalg.det(axes) <= 0:
        raise ValueError('non-rigid actor axes')
    return Rotation.from_matrix(axes.T), matrix[3, :3] * UsdGeom.GetStageMetersPerUnit(stage)


def _fixed_basket(stage, path):
    from pxr import Usd, UsdGeom, UsdPhysics
    root = stage.GetPrimAtPath(path)
    if not root:
        raise ValueError('missing basket root')
    ancestors = []
    prim = root.GetParent()
    while prim and not prim.IsPseudoRoot():
        ancestors.append(prim)
        prim = prim.GetParent()
    subtree = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in subtree):
        raise ValueError('missing static collision geometry')
    for prim in subtree + ancestors:
        if (prim.HasAPI(UsdPhysics.ArticulationRootAPI) or
                (prim.HasAPI(UsdPhysics.RigidBodyAPI) and
                 UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is not False)):
            raise ValueError('basket contains a simulated body')
        xform = UsdGeom.Xformable(prim)
        if xform and xform.TransformMightBeTimeVarying():
            raise ValueError('animated basket transform')
    rot, pos = _rigid_world(stage, path)
    return np.r_[pos, rot.as_quat()]


def socket_contours(stage, root):
    from tube_evaluation import _openings, visible_mesh
    # Identify the asset's actual perforated plate. Compute each aperture from
    # its visible mid-thickness cross-section in the base link's rigid frame.
    path = root + '/E_part_01_39/P_6ae187f8ffadf82'
    triangles = visible_mesh(stage, path)
    rp, pp = _rigid_world(stage, path)
    rb, pb = _rigid_world(stage, root)
    plate = rb.inv().apply(rp.apply(triangles.reshape(-1, 3)) + (pp - pb) * 1000).reshape(-1, 3, 3)
    low, high = plate[:,:,2].min(), plate[:,:,2].max()
    height = float((low + high) / 2)
    holes = _openings(plate, height)
    if len(holes) != 4 or any(not h.is_valid or h.area <= 0 for h in holes):
        raise ValueError(f'expected four visible plate apertures, observed {len(holes)}')
    return height, holes


def seat_at_plane(vertices, faces, height, holes):
    from shapely.geometry import MultiPoint
    z = vertices[:, 2]
    low, high = float(z.min()), float(z.max())
    result = {'socket_id': None, 'inside': False, 'shell_min_z_mm': low, 'shell_max_z_mm': high}
    if low >= height:
        return result
    if high <= height:
        # A submerged shell does not intersect the aperture plane; its socket
        # membership requires a verified cavity profile below this height.
        result['inside'] = None
        return result
    from tube_evaluation import _segments
    segments = _segments(vertices[faces], height)
    if not len(segments):
        result['inside'] = None
        return result
    shell = MultiPoint(segments.reshape(-1, 2)).convex_hull
    contained = [i for i, hole in enumerate(holes) if hole.covers(shell)]
    if len(contained) == 1:
        idx = contained[0]
        result.update(socket_id=f'socket_{idx}', inside=True,
                      section_clearance_mm=float(holes[idx].boundary.distance(shell)))
    elif any(hole.intersects(shell) for hole in holes):
        result['inside'] = None  # The measured section straddles a lip.
    return result


def link_paths(view):
    return [str(path) for path in view.link_paths[0]]


class EggPoseAudit:
    def __init__(self, run, session, host, active_callable):
        from isaac_storage import atomic_write_text, link_shared_asset
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import UsdGeom
        import omni.usd
        from tube_evaluation import visible_mesh

        self.root = Path(run) / 'private-egg-audit'
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.session, self.active = session, active_callable
        self.arch = None
        self.closed = False
        self.segment = 0
        self.rows = []
        self.tasks = deque()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.rigids, self.articulations = {}, []
        self.vertices = {}
        self.hinge_limits = None
        self.holder = None
        self.static_basket = None
        self.static_basket_top = None
        self.sockets = None
        self.egg_faces = {}
        actors, missing, geometry = {}, {}, {}
        stage = omni.usd.get_context().get_stage()
        sim = SimulationManager.get_physics_sim_view()
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
            raise ValueError('egg audit requires a metre stage')
        groups = session.environment.scene_manager.layout_manager.object_records_by_type
        records = [row for group in groups.values() for row in group.layout_records_by_env[0]]
        labels = {r['label']: str(r['prim_path']) for r in records if r.get('label') and r.get('prim_path')}
        baskets = {str(r['prim_path']) for r in records if '/egg_basket/' in str(r.get('prim_path'))}
        for key in [f'target{i}' for i in range(4)] + ['basket']:
            try:
                path = labels[key] if key != 'basket' else next(iter(baskets)) if len(baskets) == 1 else labels['egg_basket']
                actors[key] = path
                if key == 'basket':
                    try:
                        self.static_basket = _fixed_basket(stage, path)
                        continue
                    except ValueError:
                        pass
                view = sim.create_rigid_body_view(path)
                if view.count != 1:
                    raise ValueError('expected one live rigid body')
                self.rigids[key] = view
            except Exception as exc:
                missing[key] = repr(exc)
        for key in ['holder', 'robot0', 'robot1']:
            try:
                path = labels['egg_holder'] if key == 'holder' else f'/World/envs/env_0/{key}/Geometry'
                view = sim.create_articulation_view(path)
                if view.count != 1:
                    raise ValueError('expected one articulation')
                names = list(view.shared_metatype.link_names)
                paths = link_paths(view)
                select = {}
                if key == 'holder':
                    select['tray'] = names.index('E_body_5')
                    if len(names) == 2:
                        select['lid'] = 1 - select['tray']
                    else:
                        missing['lid'] = 'lid link is ambiguous'
                    self.holder = view
                else:
                    for finger in ('gripper_left', 'gripper_right'):
                        select[f'{key}/{finger}'] = names.index(finger)
                for name, idx in select.items():
                    actors[name] = paths[idx]
                self.articulations.append((view, select))
                if key == 'holder' and view.max_dofs == 1:
                    lo, hi = array(view.get_dof_limits())[0, 0]
                    if np.isfinite([lo, hi]).all() and lo < hi:
                        self.hinge_limits = (float(lo), float(hi))
            except Exception as exc:
                missing[key] = repr(exc)
        for name, path in actors.items():
            try:
                triangles = np.ascontiguousarray(visible_mesh(stage, path), dtype=np.float64)
                if not np.isfinite(triangles).all():
                    raise ValueError('non-finite mesh')
                key = hashlib.sha256(triangles.tobytes()).hexdigest()
                file = f'visible-{key}.npy'
                if not (self.root / file).exists():
                    with (self.root / file).open('xb') as out:
                        np.save(out, triangles, allow_pickle=False)
                    if name.startswith('robot'):
                        shared_link = self.root / ('.' + file + '.shared')
                        link_shared_asset(self.root / file, shared_link)
                        os.replace(shared_link, self.root / file)
                geometry[name] = {'file': file, 'sha256': key, 'units': 'mm', 'triangles': len(triangles)}
                if name == 'basket' and self.static_basket is not None:
                    axis = Rotation.from_quat(self.static_basket[3:]).as_matrix()[2]
                    self.static_basket_top = float((triangles.reshape(-1, 3) @ axis).max() * .001 +
                                                   self.static_basket[2])
                elif name == 'basket' or name.startswith('target'):
                    vertices, idx = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
                    self.vertices[name] = vertices
                    if name.startswith('target'):
                        self.egg_faces[name] = idx.reshape(-1, 3)
            except Exception as exc:
                missing[name + '_geometry'] = repr(exc)
        try:
            self.sockets = socket_contours(stage, actors['tray'])
        except Exception as exc:
            missing['socket_contours'] = repr(exc)
        ordinal = getattr(sim, 'device_ordinal', None)
        fixes = getattr(session.environment, 'contact_corrections', None)
        profile = Path(__file__).with_name('egg_finger_contact.py')
        calibration = {'physics_device': 'cpu' if ordinal == -1 else f'cuda:{ordinal}' if ordinal is not None else None,
                       'requested_physics_device': session.config.get('physics_device'),
                       'native_device_ordinal': ordinal, 'robot': session.config.get('robot'),
                       'finger_profile_applied': bool(fixes.get('fingers')) if isinstance(fixes, dict) else None,
                       'finger_profile_sha256': hashlib.sha256(profile.read_bytes()).hexdigest()
                                                if isinstance(fixes, dict) and fixes.get('fingers') else None,
                       'position_unit': 'm', 'impulse_unit': 'N·s', 'geometry_unit': 'mm',
                       'sampling_phase': 'post_native_sim_step'}
        self.gpu_pair_tensor = None
        if ordinal is not None and ordinal >= 0:
            from egg_pair_tensor import EggPairTensor
            try:
                dt = float(SimulationManager.get_physics_dt())
            except Exception:
                dt = None
            self.gpu_pair_tensor = EggPairTensor(sim, actors, dt)
        self.last = int(session.backend.physics_step())
        self.meta = {'actors': actors, 'geometry': geometry, 'unavailable': missing,
                     'sampling_phase': 'post_native_sim_step', 'position_units': 'm',
                     'quaternion_order': 'xyzw', 'pose_source': 'live PhysX tensor views',
                     'lid_joint_limits_rad': self.hinge_limits, 'lid_closed_direction': 'upper',
                     'calibration_scope': calibration, 'basket_pose_source': 'verified static USD collider' if self.static_basket is not None else 'live PhysX or missing',
                     'seating_definition': 'shell crosses visible aperture plate mid-plane; entire convex hull of shell section contained by one measured aperture',
                     'socket_plane_z_mm': self.sockets[0] if self.sockets else None,
                     'socket_contours_xy_mm': {f'socket_{i}': list(h.exterior.coords) for i,h in enumerate(self.sockets[1])} if self.sockets else {},
                     'socket_source': 'tray/E_part_01_39/P_6ae187f8ffadf82 visible mesh; sorted by measured Y then X',
                     'static_basket_top_world_z_m': self.static_basket_top,
                     'basket_clearance_definition': 'world Z of egg lowest visible vertex minus highest visible basket vertex'}
        if self.gpu_pair_tensor is not None:
            self.meta['gpu_pair_tensor'] = self.gpu_pair_tensor.scope
        atomic_write_text(self.root / 'metadata.json', json.dumps(self.meta, ensure_ascii=False, indent=2), mode=0o600)
        host.subscribe_physics(self._post_step)

    def _post_step(self):
        if self.closed:
            return
        step = int(self.session.backend.physics_step())
        previous, self.last = self.last, step
        action = self.active()
        if not action:
            return
        positions, orientations, errors = {}, {}, {}
        def collect(name, value):
            v = np.asarray(value, dtype=float)
            if v.shape != (7,) or not np.isfinite(v).all() or abs(np.linalg.norm(v[3:]) - 1) > 1e-3:
                raise ValueError('invalid PhysX body transform')
            positions[name], orientations[name] = v[:3].tolist(), v[3:].tolist()
        if self.static_basket is not None:
            collect('basket', self.static_basket)
        for name, view in self.rigids.items():
            try:
                collect(name, array(view.get_transforms())[0])
            except Exception as exc:
                errors[name] = repr(exc)
        for view, select in self.articulations:
            try:
                transforms = array(view.get_link_transforms())[0]
                for name, idx in select.items():
                    collect(name, transforms[idx])
            except Exception as exc:
                errors[','.join(select)] = repr(exc)
        lid = None
        if self.hinge_limits:
            try:
                lo, hi = self.hinge_limits
                position = float(array(self.holder.get_dof_positions())[0, 0])
                if np.isfinite(position):
                    lid = (position - lo) / (hi - lo)
            except Exception as exc:
                errors['lid_joint'] = repr(exc)
        tensor = self.gpu_pair_tensor.sample(step) if self.gpu_pair_tensor is not None else None
        after = int(self.session.backend.physics_step())
        valid = after == step and step == previous + 1
        if not valid:
            errors['clock'] = f'previous={previous}, before_read={step}, after_read={after}'
            positions, orientations, lid = {}, {}, None
        row = {'step': step, 'source_step': step if valid else None, 'action_id': action,
               'sampling_phase': 'post_native_sim_step', 'positions': positions, 'orientations_xyzw': orientations,
               'lid_closed_ratio': lid, 'missing': errors}
        if tensor is not None:
            row['gpu_pair_tensor'] = tensor if valid else {'source_step': None, 'clock_error': errors['clock']}
        self.rows.append(row)
        if len(self.rows) >= 32:
            self._submit()

    def _submit(self):
        if not self.rows:
            return
        if len(self.tasks) >= 4:
            self.tasks[0].result()
            self.tasks.popleft()
        self.tasks.append(self.worker.submit(self._write_batch, self.rows))
        self.rows = []

    def _derive(self, row):
        positions, orientations = row['positions'], row['orientations_xyzw']
        clearance = {}
        if 'basket' in positions and (self.static_basket_top is not None or 'basket' in self.vertices):
            def heights(name):
                axis = Rotation.from_quat(orientations[name]).as_matrix()[2]
                return self.vertices[name] @ axis * 0.001 + positions[name][2]
            rim = self.static_basket_top if self.static_basket_top is not None else heights('basket').max()
            for name in self.vertices.keys() & positions.keys():
                if name.startswith('target'):
                    clearance[name] = float(heights(name).min() - rim)
        seating = {}
        if self.sockets and 'tray' in positions:
            base = Rotation.from_quat(orientations['tray']).inv()
            for name in self.egg_faces.keys() & positions.keys():
                rot = base * Rotation.from_quat(orientations[name])
                pos = base.apply(np.subtract(positions[name], positions['tray'])) * 1000
                v = rot.apply(self.vertices[name]) + pos
                seating[name] = seat_at_plane(v, self.egg_faces[name], *self.sockets)
        row.update(seating=seating, basket_clearance_m=clearance)

    def _write_batch(self, rows):
        if self.arch is None:
            from contact_archive import ContactArchive
            self.segment += 1
            self.path = self.root / f'poses-{self.segment:06d}.jsonl.gz'
            self.pending = self.path.with_name('.' + self.path.name + '.pending')
            self.arch = ContactArchive(self.pending, exclusive=True)
        for row in rows:
            self._derive(row)
            self.arch.append(row)

    def flush(self):
        self._submit()
        while self.tasks:
            self.tasks[0].result()
            self.tasks.popleft()
        if self.arch is not None:
            self.arch.close()
            os.replace(self.pending, self.path)
            self.arch = None

    def close(self):
        self.closed = True
        try:
            self.flush()
        finally:
            self.worker.shutdown()
            if self.arch is not None:
                self.arch.close()


@lru_cache(maxsize=20)
def _mesh(audit_dir, file, expected):
    import trimesh
    from tube_evaluation import Surface

    if file != f'visible-{expected}.npy':
        raise ValueError('invalid evidence mesh filename')
    triangles = np.load(Path(audit_dir) / file, allow_pickle=False)
    if hashlib.sha256(triangles.tobytes()).hexdigest() != expected:
        raise ValueError('mesh fingerprint mismatch')
    surface = Surface(triangles)
    # Match the closed-surface bench's metre-unit seam weld. Exact gap uses
    # the original unmodified triangle BVH. Record the actual maximum shift.
    from scipy.spatial import cKDTree
    mesh = trimesh.Trimesh(surface.vertices * .001, surface.faces, process=True)
    mesh.apply_scale(1000)
    shift = float(cKDTree(mesh.vertices).query(surface.vertices)[0].max())
    return surface, mesh, shift


def visible_result(audit_dir, step_row, finger, egg):
    import hppfcl

    answer = {'step': step_row.get('step'), 'finger': finger, 'egg': egg, 'gap_mm': None,
              'penetration_lower_bound_mm': None, 'method': 'triangle BVH distance and signed interior witnesses'}
    try:
        if step_row.get('sampling_phase') != 'post_native_sim_step' or step_row.get('source_step') is None or step_row['source_step'] != step_row['step']:
            raise ValueError('single post-step source clock unavailable')
        geometry = json.loads((Path(audit_dir) / 'metadata.json').read_text())['geometry']
        objects, meshes, transforms, shifts = [], [], [], []
        for key in (finger, egg):
            spec = geometry[key]
            surface, mesh, shift = _mesh(str(audit_dir), spec['file'], spec['sha256'])
            p = np.asarray(step_row['positions'][key], dtype=float) * 1000
            q = np.asarray(step_row['orientations_xyzw'][key], dtype=float)
            if p.shape != (3,) or q.shape != (4,) or not np.isfinite([*p, *q]).all() or abs(np.linalg.norm(q) - 1) > 1e-3:
                raise ValueError('invalid recorded transform')
            r = Rotation.from_quat(q)
            objects.append(hppfcl.CollisionObject(surface.bvh, hppfcl.Transform3f(r.as_matrix(), p)))
            meshes.append(mesh)
            shifts.append(shift)
            transforms.append((r, p))
        distance = hppfcl.distance(*objects, hppfcl.DistanceRequest(), hppfcl.DistanceResult())
        if not np.isfinite(distance):
            raise ValueError('geometry distance unavailable')
        answer['gap_mm'] = max(0., float(distance))
        closed = [bool(m.is_watertight and m.is_winding_consistent) for m in meshes]
        answer['closed_after_seam_weld'] = dict(zip((finger, egg), closed))
        answer['seam_weld_max_shift_mm'] = dict(zip((finger, egg), shifts))
        if not any(closed):
            raise ValueError('no closed destination surface for an interior witness')
        import trimesh
        best = 0.
        for src, dst in ((0, 1), (1, 0)):
            if not closed[dst]:
                continue
            rs, ps = transforms[src]
            rd, pd = transforms[dst]
            verts = rd.inv().apply(rs.apply(meshes[src].vertices) + (ps - pd))
            faces = verts[meshes[src].faces]
            lo, hi = meshes[dst].bounds
            chosen = faces[(faces.max(1) >= lo).all(1) & (faces.min(1) <= hi).all(1)]
            if len(chosen):
                points = np.unique(np.concatenate([chosen.reshape(-1, 3), chosen.mean(1)]), axis=0)
                interior = points[meshes[dst].contains(points)]
                if len(interior):
                    _, depths, _ = trimesh.proximity.closest_point(meshes[dst], interior)
                    best = max(best, float(depths.max()))
        answer['penetration_lower_bound_mm'] = max(0., best - sum(shifts))
        answer['zero_witness_rules_out_penetration'] = False
    except Exception as exc:
        answer['missing_reason'] = repr(exc)
    return answer

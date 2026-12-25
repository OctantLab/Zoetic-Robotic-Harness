"""Scene read tools: the model reads the simulator directly (user request 2026-11-06).

Coordinates-open mode (`privileged_scene_info`): every scene object's pose, asset
geometry/functional metadata (with functional points transformed to world), layout
records, articulation joint states, table and robot bases. Full-information
feasibility test (`scene_truth_todos` on top): the scene files, meshes, physics
properties and the task definition source as well. The live reward / success state
is NOT exposed. Sensor-only runs do not get these tools.

Names (user 2026-11-17, harness-v0.4.44): the model sees the tools as `scene_read` and
`scene_read_all` and the export folder as /task/scene_read_all/. Until v0.4.43 they
were `scene_truth`, `scene_truth_todos` and /task/scene_truth_todos/. Function names,
config keys and launch switches keep their old spelling.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation

MAX_META_CHARS = 6000
TOOL = 'scene_read'             # the name the model sees; 'scene_truth' until v0.4.43
TOOL_ALL = 'scene_read_all'     # 'scene_truth_todos' until v0.4.43
OLD_NAMES = {'scene_truth': TOOL, 'scene_truth_todos': TOOL_ALL}     # for readers of older task runs


def definitions(definition):
    return [definition(TOOL, 'Reads the simulator directly. For every scene object it returns the current pose '
                       '(position in metres, quaternion wxyz, episode frame), bounding boxes (corner points and extents), the layout record, '
                       'and joint names and positions for articulated objects; it also returns the table surface height and the robot base poses. '
                       'Where the asset defines marked points, they are returned in local and world coordinates. Which points an asset defines '
                       'varies: some objects have none, and a container may have one point for the whole object and none for its separate '
                       'compartments. Mesh shapes are not returned. Does not report task success or reward. Does not advance physics.',
                       {'labels': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional subset of object labels; default all.'}})]


def _arr(v):
    v = v.detach().cpu().numpy() if hasattr(v, 'detach') else np.asarray(v)
    return [float(x) for x in np.asarray(v, float).reshape(-1)]


def _pose_entry(key, v, pos, quat_wxyz, scale):
    R = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
    local = np.asarray(v[:3], float) * np.asarray(scale, float)
    row = {'key': key, 'local': [float(x) for x in v[:3]], 'world': (R.apply(local) + np.asarray(pos)).round(5).tolist()}
    if len(v) == 7:  # [x,y,z,qw,qx,qy,qz] frame: also give the world orientation
        lq = Rotation.from_quat([v[4], v[5], v[6], v[3]])
        wq = (R * lq).as_quat()
        row['world_orientation_wxyz'] = [round(float(wq[3]), 5), round(float(wq[0]), 5), round(float(wq[1]), 5), round(float(wq[2]), 5)]
    return row


def _is_vec(v):
    return isinstance(v, list) and len(v) in (3, 7) and all(isinstance(x, (int, float)) for x in v)


def _world_points(node, pos, quat_wxyz, scale, path='', out=None, link_pose=None):
    """Transform metadata positions and 7-element frames ([x,y,z,qw,qx,qy,qz]) to world.

    An entry that names a `base_link` is expressed in that link's frame (as the original
    LayoutManager.get_functional_points does), so hinge/button/lever points follow joint motion.
    """
    out = [] if out is None else out
    if isinstance(node, dict):
        base = node.get('base_link')
        if base and link_pose is not None:
            moved = link_pose(base)
            if moved is not None:
                pos, quat_wxyz = moved; path = f'{path}@{base}'
            else:
                path = f'{path}@{base}(link pose unavailable; object root used)'
        for k, v in node.items():
            p = f'{path}/{k}'
            named = any(t in k.lower() for t in ('position', 'point', 'center', 'pos', 'frame', 'pose'))
            if named and _is_vec(v):
                out.append(_pose_entry(p, v, pos, quat_wxyz, scale))
            elif named and isinstance(v, list) and v and all(_is_vec(x) for x in v):
                out.extend(_pose_entry(f'{p}[{i}]', x, pos, quat_wxyz, scale) for i, x in enumerate(v[:16]))
            else:
                _world_points(v, pos, quat_wxyz, scale, p, out, link_pose)
    elif isinstance(node, list):
        for i, v in enumerate(node[:64]):
            _world_points(v, pos, quat_wxyz, scale, f'{path}[{i}]', out, link_pose)
    return out


def _usd_pose(lm, inst):
    """Episode-local pose of a (static) object from its USD prim world transform."""
    import omni.usd
    from pxr import UsdGeom, Usd
    obj = lm.get_scene_object(0, inst)
    path = getattr(obj, 'usd_prim_path', None) or getattr(obj, 'prim_path', None) or getattr(obj, '_prim_path', None)
    if obj is None or path is None: raise LookupError(f'object {inst} was not created in this scene')   # v0.4.37
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = np.asarray(m.ExtractTranslation(), float); q = m.ExtractRotationQuat()
    origin = np.asarray(_arr(getattr(obj, 'env_origin', [0, 0, 0]))[:3], float)
    return (t - origin).tolist(), [float(q.GetReal()), *[float(x) for x in q.GetImaginary()]]


class SceneTruthNotAllowed(PermissionError):
    pass


def require_truth_access(session, host_bench=False):
    """v0.4.9 runtime guard: scene truth is read only in a truth run (`privileged_scene_info`) or by a host bench that has
    no policy model (calibration, device benches). Anything else is a leak of hidden scene state and stops the caller."""
    if session.config.get('privileged_scene_info') or host_bench: return
    raise SceneTruthNotAllowed('scene read called in a run without privileged_scene_info (not a coordinates-open run, not a host bench)')


def scene_truth(session, args, *, host_bench=False):
    require_truth_access(session, host_bench)
    env = session.backend.scene_access(host_bench); lm = env.scene_manager.layout_manager   # T2 step 12: through the backend's gate
    wanted = set(args.get('labels') or [])
    known = list(lm.get_labels_by_prefix(0, ''))
    unknown = sorted(wanted - set(known))
    if unknown:
        # v0.4.8: an unknown label used to give an empty list, which a program read as "nothing there".
        return {'success': False, 'code': 'unknown_labels', 'unknown_labels': unknown, 'labels_in_scene': sorted(known),
                'error': 'no object has these labels; nothing was looked up. Use labels_in_scene.',
                'objects': [], 'physics_advanced': False, 'task_success_reported': False}
    objects = []
    for label in known:
        if wanted and label not in wanted: continue
        row = {'label': label}
        try:
            inst = lm.get_instance_name(0, label); row['type'] = lm.instance_type_by_env[0].get(inst)
            try:
                pos, quat = lm.get_instance_pose(0, label=label)
            except Exception as exc:
                pos = quat = None; row['pose_source_note'] = f'layout manager pose failed ({type(exc).__name__}); USD world transform used'
            if pos is None:
                pos, quat = _usd_pose(lm, inst)
            if pos is not None:
                row['position_m'] = _arr(pos)[:3]; row['orientation_wxyz'] = _arr(quat)[:4]
            rec = next((o for t in lm.object_records_by_type.values() for o in t.layout_records_by_env[0] if o.get('label') == label), {})
            row['layout'] = {k: rec.get(k) for k in ('category', 'category_idx', 'relative_plane', 'scale', 'default_pos', 'default_ori') if k in rec}
            md = lm.get_instance_metadata(0, inst_name=inst) or {}
            geom = md.get('geometry', {}) if isinstance(md, dict) else {}
            row['geometry'] = {k: geom.get(k) for k in ('aligned_bbox', 'oriented_bbox', 'bbox', 'center', 'radius') if k in geom}
            if isinstance(md, dict) and 'physics' in md: row['physics_size'] = md['physics'].get('size')
            func = {k: md[k] for k in ('active', 'passive', 'functional') if isinstance(md, dict) and k in md}
            text = json.dumps(func, default=str)
            row['functional_metadata'] = func if len(text) <= MAX_META_CHARS else {'truncated': text[:MAX_META_CHARS]}
            if 'position_m' in row:
                def link_pose(name, _inst=inst):
                    try:
                        obj = lm.get_scene_object(0, _inst)
                        lp = np.asarray(_arr(obj.get_link_pose(name)), float)
                        origin = np.asarray(_arr(lm.scene_manager.env_origins[0]), float)[:3]
                        return (lp[:3] - origin).tolist(), lp[3:7].tolist()
                    except Exception:
                        return None
                row['functional_points_world'] = _world_points(func, row['position_m'], row['orientation_wxyz'], rec.get('scale') or [1, 1, 1],
                                                               link_pose=link_pose)[:60]
            if row.get('type') == 'articulation':
                obj = lm.get_scene_object(0, inst)
                for getter in ('get_joint_positions', 'get_joints_state'):
                    if hasattr(obj, getter):
                        try:
                            v = getattr(obj, getter)(); row['joint_positions'] = _arr(v.positions if hasattr(v, 'positions') else v); break
                        except Exception: pass
                if hasattr(obj, 'dof_names'): row['joint_names'] = list(obj.dof_names)
        except Exception as exc:
            row['error'] = f'{type(exc).__name__}: {str(exc)[:160]}'
        objects.append(row)
    robots = {}
    for arm, robot in session.robots.items():
        try: robots[arm] = {'base_pose_xyz_wxyz': _arr(robot.entity_origin_pose)}
        except Exception: pass
    table = getattr(lm, 'table_info', [{}])[0]
    return {'source': 'simulator direct read', 'frame': 'episode-local, metres',
            'table': {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in table.items()} if isinstance(table, dict) else str(table),
            'robots': robots, 'objects': objects, 'physics_advanced': False, 'task_success_reported': False}


# ---------------------------------------------------------------------------------------------
# scene_truth_todos (user request 2026-11-10): everything the simulator knows about the scene.
# scene_truth gives poses and asset metadata only; this adds the actual geometry (every mesh of
# every object, in metres, in the object's own frame), the scene USD, physics properties, the
# layout and asset documents and the task definition. Files go to /task/scene_truth_todos/ in the
# policy's workspace; the tool returns an index plus measured sizes. Live reward / success state
# is still not reported.
# ---------------------------------------------------------------------------------------------
TODOS_DIR = TOOL_ALL            # /task/scene_read_all/ ; 'scene_truth_todos' until v0.4.43
TODOS_MAX_GROUP_VERTICES = 4_000_000
TODOS_MAX_USDA_BYTES = 256 << 20


def todos_definitions(definition):
    return [definition(TOOL_ALL, f'The complete simulator description of the scene. Everything {TOOL} returns, plus '
                       f'the actual geometry and scene description, written as files under /task/{TODOS_DIR}/ that your CLI can read: '
                       'scene.usda (the whole flattened simulator stage) and objects/<label>.usda (each object subtree); '
                       'meshes/<label>.npz for every scene object, the table, room and robot (keys: vertices_m float32 N x 3 in the '
                       'object root frame with scale applied, faces int32 M x 3, mesh_index per face, plus meshes/<label>.json naming each '
                       'mesh, whether it is a collider, its collision approximation and analytic shapes); per object the measured mesh '
                       'bounding box (object frame and world), lowest and highest world z, mass, centre of mass, friction and restitution '
                       'of bound physics materials, contact offsets and joints; the layout record file, the full asset metadata and the '
                       f'task definition source (which contains the original success conditions). Asset metadata sizes in {TOOL} can '
                       'differ from the real mesh: prefer the measured mesh values. Static files are written once; poses are refreshed on '
                       'every call. The live reward / success state is not reported. Does not advance physics.',
                       {'labels': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional subset of object labels for the returned summary; files always cover everything.'},
                        'refresh_files': {'type': 'boolean', 'description': 'Rewrite the exported files (default false: written once per run).'}})]


def _np_matrix(m):
    return np.array([[m[i][j] for j in range(4)] for i in range(4)], float)


def _safe(name):
    return ''.join(c if c.isalnum() or c in '-_' else '_' for c in str(name)) or 'unnamed'


def _triangles(counts, indices):
    faces = []; k = 0
    for n in counts:
        poly = indices[k:k + n]; k += n
        for i in range(1, n - 1): faces.append((poly[0], poly[i], poly[i + 1]))
    return np.asarray(faces, np.int32).reshape(-1, 3)


def _collision_info(prim, UsdPhysics):
    """(is collider, approximation, contact/rest offsets) looking at the prim and its ancestors."""
    p = prim; collider = False; approx = None; offsets = {}
    while p and p.IsValid() and str(p.GetPath()) != '/':
        if p.HasAPI(UsdPhysics.CollisionAPI):
            enabled = p.GetAttribute('physics:collisionEnabled')
            collider = collider or (enabled.Get() is not False if enabled and enabled.IsValid() else True)
        a = p.GetAttribute('physics:approximation')
        if approx is None and a and a.IsValid() and a.Get(): approx = str(a.Get())
        for key in ('physxCollision:contactOffset', 'physxCollision:restOffset'):
            v = p.GetAttribute(key)
            if key not in offsets and v and v.IsValid() and v.Get() is not None: offsets[key.split(':')[1]] = float(v.Get())
        p = p.GetParent()
    return collider, approx, offsets


def _physics_material(prim, UsdShade, UsdPhysics):
    try:
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
        if not material: return None
        mp = material.GetPrim(); out = {'material_prim': str(mp.GetPath())}
        for key in ('physics:staticFriction', 'physics:dynamicFriction', 'physics:restitution', 'physics:density'):
            v = mp.GetAttribute(key)
            if v and v.IsValid() and v.Get() is not None: out[key.split(':')[1]] = float(v.Get())
        return out
    except Exception:
        return None


def _publish_json(path, value, **options):
    from isaac_storage import atomic_write_text

    atomic_write_text(path, json.dumps(value, **options))


def _export_group(stage, root_prim, label, folder, mods, skip_under=()):
    """Write every mesh under root_prim in the root's rigid frame (metres, scale applied). Returns a summary dict."""
    Usd, UsdGeom, UsdPhysics, UsdShade, Gf = mods
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    root_world = Gf.Matrix4d(cache.GetLocalToWorldTransform(root_prim))
    rigid = Gf.Matrix4d(root_world).RemoveScaleShear(); to_root = np.linalg.inv(_np_matrix(rigid))
    vertices = []; faces = []; mesh_index = []; meshes = []; shapes = []; offset = 0; total = 0
    extra_collider_points = []
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if any(path == s or path.startswith(s + '/') for s in skip_under): continue
        if not prim.IsA(UsdGeom.Gprim): continue
        imageable = UsdGeom.Imageable(prim)
        collider, approx, offsets = _collision_info(prim, UsdPhysics)
        world = _np_matrix(cache.GetLocalToWorldTransform(prim)) @ to_root   # row-vector convention: p_root = p_local @ M
        row = {'prim': path, 'type': prim.GetTypeName(), 'collider': bool(collider), 'collision_approximation': approx, **offsets,
               'purpose': str(imageable.GetPurposeAttr().Get()), 'physics_material': _physics_material(prim, UsdShade, UsdPhysics)}
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim); points = mesh.GetPointsAttr().Get(); counts = mesh.GetFaceVertexCountsAttr().Get(); idx = mesh.GetFaceVertexIndicesAttr().Get()
            if points is None or counts is None or idx is None or len(points) == 0: continue
            total += len(points)
            if total > TODOS_MAX_GROUP_VERTICES: row['skipped'] = 'vertex cap reached'; meshes.append(row); continue
            v = np.asarray(points, float); v = (np.c_[v, np.ones(len(v))] @ world)[:, :3]
            f = _triangles(list(counts), list(idx))
            row.update(mesh_index=len(meshes), vertices=int(len(v)), triangles=int(len(f)),
                       bbox_min_m=v.min(0).round(5).tolist(), bbox_max_m=v.max(0).round(5).tolist())
            vertices.append(v.astype(np.float32)); faces.append(f + offset); mesh_index.append(np.full(len(f), len(meshes), np.int32)); offset += len(v)
            meshes.append(row)
        else:
            # analytic shapes (Cube, Sphere, Cylinder, Capsule, Cone): parameters and the local-to-root transform
            params = {}
            for attr in ('size', 'radius', 'height', 'axis', 'extent'):
                a = prim.GetAttribute(attr)
                if a and a.IsValid() and a.Get() is not None:
                    value = a.Get(); params[attr] = [list(map(float, x)) for x in value] if attr == 'extent' else (str(value) if attr == 'axis' else float(value))
            row.update(parameters=params, local_to_root_row_major=world.round(6).tolist())
            extent = params.get('extent')
            if extent:
                lo, hi = np.asarray(extent[0], float), np.asarray(extent[1], float)
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                corners = (np.c_[corners, np.ones(8)] @ world)[:, :3]
                row['bbox_min_m'] = corners.min(0).round(5).tolist(); row['bbox_max_m'] = corners.max(0).round(5).tolist()
                row['extents_m'] = (corners.max(0) - corners.min(0)).round(5).tolist()
                if collider: extra_collider_points.append(corners)
            shapes.append(row)
    summary = {'label': label, 'root_prim': str(root_prim.GetPath()), 'meshes': len(meshes), 'analytic_shapes': len(shapes),
               'collider_shapes': [{'prim': x['prim'].split('/')[-1], 'type': x['type'], 'extents_m': x.get('extents_m'),
                                    'centre_m': None if 'bbox_min_m' not in x else ((np.asarray(x['bbox_min_m']) + np.asarray(x['bbox_max_m']))/2).round(5).tolist()}
                                   for x in shapes if x.get('collider')][:24]}
    if not vertices and extra_collider_points:
        C = np.concatenate(extra_collider_points)
        summary.update(collider_bbox_object_frame_m={'min': C.min(0).round(5).tolist(), 'max': C.max(0).round(5).tolist(), 'extents': (C.max(0) - C.min(0)).round(5).tolist(),
                                                     'from': 'analytic collider shapes'})
        summary['_vertices'] = C
    if vertices:
        V = np.concatenate(vertices); F = np.concatenate(faces); M = np.concatenate(mesh_index)
        np.savez_compressed(folder / 'meshes' / f'{_safe(label)}.npz', vertices_m=V, faces=F, mesh_index=M)
        collide = [m for m in meshes if m.get('collider') and 'mesh_index' in m]
        ids = {m['mesh_index'] for m in collide}; used = np.unique(F[np.isin(M, list(ids))]) if ids else np.arange(len(V))
        C = V[used] if len(used) else V
        source = 'collider meshes' if ids else 'all meshes (no collider flag found)'
        if extra_collider_points:
            # analytic collider shapes (boxes, spheres ...) are the real collision geometry when present
            C = np.concatenate(extra_collider_points + ([V[used]] if ids else [])); source = 'analytic collider shapes' + (' and collider meshes' if ids else '')
        summary.update(mesh_file=f'/task/{TODOS_DIR}/meshes/{_safe(label)}.npz', vertices=int(len(V)), triangles=int(len(F)),
                       mesh_bbox_object_frame_m={'min': V.min(0).round(5).tolist(), 'max': V.max(0).round(5).tolist(), 'extents': (V.max(0) - V.min(0)).round(5).tolist()},
                       collider_bbox_object_frame_m={'min': C.min(0).round(5).tolist(), 'max': C.max(0).round(5).tolist(), 'extents': (C.max(0) - C.min(0)).round(5).tolist(),
                                                     'from': source})
        summary['_vertices'] = C
    _publish_json(folder / 'meshes' / f'{_safe(label)}.json', {'label': label, 'root_prim': str(root_prim.GetPath()),
        'frame': 'object root, rotation and translation only; metres; scale already applied', 'meshes': meshes, 'analytic_shapes': shapes}, indent=1)
    summary['mesh_index_file'] = f'/task/{TODOS_DIR}/meshes/{_safe(label)}.json'
    return summary


def _mass_properties(root_prim, mods):
    Usd, UsdGeom, UsdPhysics, UsdShade, Gf = mods
    bodies = []
    for prim in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        row = {}
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            row['rigid_body'] = True
            for key in ('physics:rigidBodyEnabled', 'physics:kinematicEnabled'):
                v = prim.GetAttribute(key)
                if v and v.IsValid() and v.Get() is not None: row[key.split(':')[1]] = bool(v.Get())
        if prim.HasAPI(UsdPhysics.MassAPI):
            for key in ('physics:mass', 'physics:density'):
                v = prim.GetAttribute(key)
                if v and v.IsValid() and v.Get() is not None: row[key.split(':')[1]] = float(v.Get())
            v = prim.GetAttribute('physics:centerOfMass')
            center = v.Get() if v and v.IsValid() else None
            if center is not None:
                coords = [float(x) for x in center]
                if np.isfinite(coords).all():
                    row['center_of_mass_local'] = coords
                else:
                    # MassAPI uses (-inf,-inf,-inf) when no explicit center is available.
                    row['center_of_mass_local'] = None
                    row['center_of_mass_status'] = ('unspecified' if np.isneginf(coords).all()
                                                    else 'invalid_nonfinite_attribute')
        if prim.IsA(UsdPhysics.Joint):
            row['joint'] = prim.GetTypeName()
            for key in ('physics:axis', 'physics:lowerLimit', 'physics:upperLimit'):
                v = prim.GetAttribute(key)
                if v and v.IsValid() and v.Get() is not None: row[key.split(':')[1]] = v.Get() if isinstance(v.Get(), str) else float(v.Get())
        if row: bodies.append({'prim': str(prim.GetPath()), **row})
    return bodies


def scene_truth_todos(session, public_root, args, task_source_root=None):
    require_truth_access(session)
    import shutil
    from pathlib import Path
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Gf, Sdf
    mods = (Usd, UsdGeom, UsdPhysics, UsdShade, Gf)
    folder = Path(public_root) / 'task' / TODOS_DIR
    marker = folder / 'index.json'; refresh = bool(args.get('refresh_files')) or not marker.exists()
    base = scene_truth(session, {})
    env = session.backend.scene_access(); lm = env.scene_manager.layout_manager   # T2 step 12
    stage = omni.usd.get_context().get_stage()
    static = json.loads(marker.read_text()) if marker.exists() and not refresh else None
    if static is None:
        for sub in ('meshes', 'objects', 'documents'): (folder / sub).mkdir(parents=True, exist_ok=True)
        static = {'files': {}, 'objects': {}, 'static_groups': {}, 'robots': {}, 'errors': []}
        # 1. whole stage, flattened
        flat = None
        try:
            flat = stage.Flatten()
            flat.Export(str(folder / 'scene.usdc')); static['files']['scene_usdc'] = f'/task/{TODOS_DIR}/scene.usdc'
            flat.Export(str(folder / 'scene.usda'))
            if (folder / 'scene.usda').stat().st_size > TODOS_MAX_USDA_BYTES:
                size = (folder / 'scene.usda').stat().st_size; (folder / 'scene.usda').unlink()
                static['files']['scene_usda'] = None; static['errors'].append(f'scene.usda would be {size >> 20} MiB; only scene.usdc kept')
            else: static['files']['scene_usda'] = f'/task/{TODOS_DIR}/scene.usda'
        except Exception as exc: static['errors'].append(f'stage export: {type(exc).__name__}: {str(exc)[:160]}')
        # 2. every labelled object
        records = {o.get('label'): o for t in lm.object_records_by_type.values() for o in t.layout_records_by_env[0] if o.get('label')}
        claimed = []
        for label, rec in records.items():
            row = {'label': label}
            try:
                path = rec.get('prim_path'); prim = stage.GetPrimAtPath(path) if path else None
                if prim is None or not prim.IsValid(): raise ValueError(f'prim not found: {path}')
                claimed.append(str(prim.GetPath()))
                summary = _export_group(stage, prim, label, folder, mods)
                row.update({k: v for k, v in summary.items() if not k.startswith('_')})
                C = summary.get('_vertices')
                if C is not None: row['_collider_vertices_file'] = True; np.save(folder / 'meshes' / f'.{_safe(label)}-collider.npy', C.astype(np.float32))
                row['bodies_and_joints'] = _mass_properties(prim, mods)
                try:
                    obj = lm.get_scene_object(0, rec.get('inst_name'))
                    for name, getter in (('mass_kg', 'get_mass'), ('centre_of_mass', 'get_com'), ('density', 'get_density')):
                        if hasattr(obj, getter):
                            try:
                                value = getattr(obj, getter)()
                                row['live_' + name] = float(value) if np.ndim(value) == 0 else [np.asarray(v, float).round(6).tolist() for v in value] if isinstance(value, tuple) else np.asarray(value, float).round(6).tolist()
                            except Exception: pass
                except Exception: pass
                row['asset_file'] = Path(str(rec.get('usd_path') or '')).name or None
                md = lm.get_instance_metadata(0, inst_name=rec.get('inst_name'))
                if md is not None:
                    _publish_json(folder / 'documents' / f'metadata-{_safe(label)}.json', md, indent=1, default=str)
                    row['asset_metadata_file'] = f'/task/{TODOS_DIR}/documents/metadata-{_safe(label)}.json'
                if flat is not None:
                    try:
                        layer = Sdf.Layer.CreateAnonymous('.usda'); Sdf.CreatePrimInLayer(layer, '/' + _safe(label))
                        Sdf.CopySpec(flat, prim.GetPath(), layer, Sdf.Path('/' + _safe(label)))
                        layer.Export(str(folder / 'objects' / f'{_safe(label)}.usda')); row['usda_file'] = f'/task/{TODOS_DIR}/objects/{_safe(label)}.usda'
                    except Exception as exc: row['usda_error'] = f'{type(exc).__name__}: {str(exc)[:120]}'
            except Exception as exc:
                row['error'] = f'{type(exc).__name__}: {str(exc)[:200]}'
            static['objects'][label] = row
        # 3. robots and the static scene (table, room, background, ground): everything else that has geometry
        robot_roots = {}
        try:
            manager = env.robot_manager
            for robot, art in zip(manager.robot_list, manager.robot_key):
                name = robot.arm_name.split('_')[0]; path = None
                for getter in (lambda: art.root_physx_view.prim_paths[0], lambda: art.cfg.prim_path, lambda: art.prim_paths[0]):
                    try:
                        path = str(getter()); break
                    except Exception: continue
                if not path: continue
                prim = stage.GetPrimAtPath(path)
                # the articulation root may be a link; export from the robot's top prim
                while prim.IsValid() and prim.GetParent().IsValid() and not prim.GetParent().IsPseudoRoot() and prim.GetParent().GetName() not in ('World',) \
                        and not prim.GetParent().GetName().startswith('env'):
                    prim = prim.GetParent()
                if prim.IsValid() and str(prim.GetPath()) not in robot_roots.values(): robot_roots[f'robot_{name}'] = str(prim.GetPath())
        except Exception as exc: static['errors'].append(f'robots: {type(exc).__name__}: {str(exc)[:160]}')
        for name, path in robot_roots.items():
            try:
                summary = _export_group(stage, stage.GetPrimAtPath(path), name, folder, mods)
                static['robots'][name] = {k: v for k, v in summary.items() if not k.startswith('_')}
                static['robots'][name]['note'] = ('robot meshes at the pose the USD stage held when exported (not updated with joint motion); '
                                                 'use /robot/design for the kinematic model and the observation packet for live joint angles')
                claimed.append(path)
            except Exception as exc: static['errors'].append(f'{name}: {type(exc).__name__}: {str(exc)[:160]}')
        try:
            tops = {}
            for prim in stage.Traverse():
                if not prim.IsA(UsdGeom.Gprim): continue
                path = str(prim.GetPath())
                if any(path == c or path.startswith(c + '/') for c in claimed): continue
                parts_ = path.strip('/').split('/')
                depth = 3 if len(parts_) > 3 and parts_[1] == 'envs' else 2
                top = '/' + '/'.join(parts_[:min(depth + 1, len(parts_) - 1) or 1])
                tops.setdefault(top, 0); tops[top] += 1
            for top in sorted(tops):
                prim = stage.GetPrimAtPath(top); label = 'static_' + _safe(top.strip('/').replace('/', '_'))
                try:
                    summary = _export_group(stage, prim, label, folder, mods, skip_under=claimed)
                    summary.pop('_vertices', None)
                    cache = UsdGeom.XformCache(Usd.TimeCode.Default()); rigid = Gf.Matrix4d(cache.GetLocalToWorldTransform(prim)).RemoveScaleShear()
                    t = rigid.ExtractTranslation(); q = rigid.ExtractRotationQuat()
                    summary['root_pose_stage_xyz_wxyz'] = [float(t[0]), float(t[1]), float(t[2]), float(q.GetReal()), *[float(x) for x in q.GetImaginary()]]
                    static['static_groups'][label] = summary
                except Exception as exc: static['errors'].append(f'{label}: {type(exc).__name__}: {str(exc)[:160]}')
        except Exception as exc: static['errors'].append(f'static scene: {type(exc).__name__}: {str(exc)[:160]}')
        # 4. documents: layout records, table, task definition
        try:
            _publish_json(folder / 'documents' / 'layout-records.json',
                          {t: r.layout_records_by_env[0] for t, r in lm.object_records_by_type.items()}, indent=1, default=str)
            static['files']['layout_records'] = f'/task/{TODOS_DIR}/documents/layout-records.json'
        except Exception as exc: static['errors'].append(f'layout records: {type(exc).__name__}: {str(exc)[:160]}')
        try:
            task = session.config['task']; root = Path(task_source_root) if task_source_root else None
            for rel in (f'tasks/{task}.py', f'config/{task}.yml'):
                src = root / rel if root else None
                if src is not None and src.is_file():
                    shutil.copyfile(src, folder / 'documents' / src.name); static['files'][f'task_{src.suffix[1:]}'] = f'/task/{TODOS_DIR}/documents/{src.name}'
        except Exception as exc: static['errors'].append(f'task definition: {type(exc).__name__}: {str(exc)[:160]}')
        try:
            origin = [float(x) for x in np.asarray(_arr(env.scene_manager.env_origins[0]), float)[:3]]
        except Exception: origin = [0., 0., 0.]
        static['env_origin_stage_m'] = origin
        static['frames'] = (f'object poses in {TOOL} and below are episode-local (stage position minus env_origin_stage_m), metres, quaternion wxyz. '
                            'Mesh files are in each object root frame: world_point = R(orientation_wxyz) @ vertex + position_m.')
        _publish_json(marker, static, indent=1, default=str)
    # live part: poses and world extents from the measured meshes
    wanted = set(args.get('labels') or [])
    objects = []
    for row in base['objects']:
        label = row['label']
        if wanted and label not in wanted: continue
        extra = dict(static['objects'].get(label) or {})
        extra.pop('_collider_vertices_file', None)
        try:
            C = np.load(folder / 'meshes' / f'.{_safe(label)}-collider.npy'); w, x, y, z = row['orientation_wxyz']
            W = Rotation.from_quat([x, y, z, w]).apply(C.astype(float)) + np.asarray(row['position_m'], float)
            extra['world_now'] = {'aabb_min_m': W.min(0).round(4).tolist(), 'aabb_max_m': W.max(0).round(4).tolist(),
                                  'lowest_z_m': round(float(W[:, 2].min()), 4), 'highest_z_m': round(float(W[:, 2].max()), 4)}
        except Exception:
            pass
        objects.append({**row, 'actual_geometry': extra})
    return {'source': 'simulator direct read, complete', 'frame': base['frame'], 'frames': static.get('frames'),
            'table': base['table'], 'robots': {**base['robots'], 'geometry': static.get('robots')}, 'objects': objects,
            'static_scene': static.get('static_groups'), 'files': static.get('files'), 'export_errors': static.get('errors'),
            'directory': f'/task/{TODOS_DIR}/', 'env_origin_stage_m': static.get('env_origin_stage_m'),
            'how_to_read': f'numpy.load("/task/{TODOS_DIR}/meshes/<label>.npz") gives vertices_m, faces, mesh_index; the .json beside it names each mesh and says '
                           'which ones are colliders. .usda files are plain text.',
            'physics_advanced': False, 'task_success_reported': False}

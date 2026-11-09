"""Privileged scene-truth tool (user-requested oracle experiment, 2026-11-06).

Exposes live Isaac Sim ground truth to the policy: every scene object's pose,
asset geometry/functional metadata (with functional points transformed to
world), layout records, articulation joint states, table and robot bases.
Original task reward/success is NOT exposed. Enabled only by the
`privileged_scene_info` config flag; ordinary runs keep the isolation rules.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation

MAX_META_CHARS = 6000


def definitions(definition):
    return [definition('scene_truth', 'PRIVILEGED SIMULATOR TRUTH (oracle experiment). Returns the live ground-truth pose '
                       '(position m, quaternion wxyz, episode frame), asset geometry (bounding-box extents, physical size), '
                       'functional points (handles, slots, support points; local and world coordinates), layout records, '
                       'articulation joint positions, table surface height and robot base poses for every scene object. '
                       'Does not report task success or reward. Does not advance physics.',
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
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(path)
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t = np.asarray(m.ExtractTranslation(), float); q = m.ExtractRotationQuat()
    origin = np.asarray(_arr(getattr(obj, 'env_origin', [0, 0, 0]))[:3], float)
    return (t - origin).tolist(), [float(q.GetReal()), *[float(x) for x in q.GetImaginary()]]


def scene_truth(session, args):
    env = session.environment; lm = env.scene_manager.layout_manager
    wanted = set(args.get('labels') or [])
    objects = []
    for label in lm.get_labels_by_prefix(0, ''):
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
    return {'source': 'privileged simulator ground truth (oracle experiment)', 'frame': 'episode-local, metres',
            'table': {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in table.items()} if isinstance(table, dict) else str(table),
            'robots': robots, 'objects': objects, 'physics_advanced': False, 'task_success_reported': False}

"""Public scene data for the two opt-in simulator information modes."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from zoetic.storage import write_atomic, write_json_atomic

MAX_META_CHARS = 6000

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


def spatial_scene(env, robot_map):
    """Match the released spatial fields, retaining v2's label-keyed object mapping."""
    lm = env.scene_manager.layout_manager
    known = list(lm.get_labels_by_prefix(0, ""))
    objects = []
    for label in known:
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
    for arm, robot in robot_map.items():
        try: robots[arm] = {'base_pose_xyz_wxyz': _arr(robot.entity_origin_pose)}
        except Exception: pass
    table = getattr(lm, 'table_info', [{}])[0]
    return {'source': 'simulator direct read', 'frame': 'episode-local, metres',
            'table': {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in table.items()} if isinstance(table, dict) else str(table),
            'robots': robots, 'objects': {row['label']: row for row in objects}, 'physics_advanced': False, 'task_success_reported': False}


def _public_value(value):
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        return [_public_value(x) for x in value]
    except TypeError:
        return str(value)


def export_scene(env, task, dest, source_root, stage, meshes):
    """Publish the flattened stage, task contract and live mesh poses from this run only."""
    from pxr import Usd

    dest.mkdir(parents=True, exist_ok=True)
    public = "/public/task/scene_read_all"
    manager = env.scene_manager.layout_manager
    records = {r["label"]: r for group in manager.object_records_by_type.values()
               for r in group.layout_records_by_env[0] if r.get("label")}
    files = {}
    # A stage snapshot can be large. Publish it once, then update current mesh poses on each call.
    usd = dest / "scene.usdc"
    if not usd.exists():
        temp = dest / f".stage-{uuid.uuid4().hex}.usdc"
        try:
            if not stage.Flatten().Export(str(temp)):
                raise RuntimeError("Could not export flattened scene")
            os.replace(temp, usd)
        finally:
            temp.unlink(missing_ok=True)
    files["initial_stage"] = f"{public}/{usd.name}"
    for group, ext in (("tasks", "py"), ("config", "yml")):
        src = source_root / group / f"{task}.{ext}"
        write_atomic(dest / src.name, src.read_bytes())
        files[group] = f"{public}/{src.name}"
    objects, physics = {}, {}
    for label, record in records.items():
        prim = stage.GetPrimAtPath(record.get("prim_path", ""))
        if not prim:
            raise ValueError(f"Cannot read USD prim for {label}")
        attrs = {}
        for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            fields = {a.GetName(): _public_value(a.Get()) for a in child.GetAuthoredAttributes()
                      if a.GetName().startswith(("physics:", "physx"))}
            if fields:
                attrs[str(child.GetPath())] = fields
        physics[label] = attrs
    write_json_atomic(dest / "physics.json", physics)
    files["authored_physics"] = f"{public}/physics.json"
    write_json_atomic(dest / "layout-records.json", records)
    files["layout_records"] = f"{public}/layout-records.json"
    for label, m in meshes.items():
        name = hashlib.sha256(label.encode()).hexdigest()[:24] + ".npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, vertices=m["vertices"], faces=m["faces"],
                            position_m=m["position_m"], orientation_wxyz=m["orientation_wxyz"])
        write_atomic(dest / name, buf.getvalue())
        objects[label] = {"mesh_npz": f"{public}/{name}", "vertices": len(m["vertices"]), "faces": len(m["faces"])}
    result = {"directory": public, "task": task, "files": files, "objects": objects,
              "objects_without_visible_mesh": sorted(set(records) - objects.keys())}
    write_json_atomic(dest / "scene_index.json", result)
    return result

def check_public_contract(tools, obs):
    """Read back the run's public artifacts through the same names advertised to a policy."""
    public_dir = (tools.run_dir / "public").resolve()
    def exists(path):
        if not isinstance(path, str) or not path.startswith("/public/"):
            return False
        file = (public_dir / path.removeprefix("/public/")).resolve()
        return file.is_relative_to(public_dir) and file.is_file() and file.stat().st_size > 0

    required = {name: False for name in ("head", "left_wrist", "right_wrist")}
    for cam in required:
        row = obs["cameras"].get(cam, {})
        required[cam] = exists(row.get("rgb_path")) and exists(row.get("calibration_path"))
        if tools.cfg.depth_enabled:
            required[cam] &= exists(row.get("depth_path"))
    required["robot_urdf"] = any((public_dir / "robot").rglob("*.urdf"))
    report = {"checks": required, "table_plane": obs.get("table_plane")}
    if tools.cfg.info_mode in ("spatial_open", "full_feasibility"):
        scene = tools.invoke("scene_read", {}, round_idx=0)
        objects = scene["objects"]
        required["scene_read"] = bool(objects) and all("label" in r and "position_m" in r and
            "orientation_wxyz" in r and "geometry" in r and "functional_points_world" in r for r in objects.values())
        report["scene_labels"] = sorted(objects)
        report["scene_object_fields"] = {k: sorted(r) for k,r in objects.items()}
        write_json_atomic(tools.run_dir / "scene-read-check.json", scene)
    if tools.cfg.info_mode == "full_feasibility":
        export = tools.invoke("scene_read_all", {}, round_idx=0)
        required["full_export"] = (all(exists(export["files"].get(k)) for k in
            ("initial_stage", "tasks", "config", "authored_physics", "layout_records"))
            and bool(export["objects"]) and all(exists(row["mesh_npz"]) for row in export["objects"].values()))
        report["export_files"] = export["files"]
        report["objects_without_visible_mesh"] = export["objects_without_visible_mesh"]
    report["ok"] = all(required.values())
    return report

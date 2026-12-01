"""M11. Frozen initial scene and native spring-button travel for host-only review."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TASKS = {
    "press_by_number", "classify_objects", "insert_tubes", "hang_mugs",
    "sweep_blocks", "match_and_pick_from_conveyor",
    "play_stacking_toy", "stack_bowls", "plug_in_charger", "fill_pen_holder",
    "arrange_largest_number", "organize_table", "play_Xylophone", "pour_liquid_into_cup",
}
MESH_TASKS = TASKS - {"press_by_number", "match_and_pick_from_conveyor"}
BUTTONS = ("button0", "button1", "button2")
TRAVEL_FIELDS = ("position_m", "lower_m", "upper_m")
TRAVEL_COLUMNS = [f"{label}:press:{key}" for label in BUTTONS for key in TRAVEL_FIELDS]
READ_ERRORS = (AttributeError, IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError)


def vector(value, size):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    values = np.asarray(value, dtype=float).reshape(size)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite measurement")
    return values.tolist()


def file_info(filename):
    path = Path(filename).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest()}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=1)
        stream.write("\n")
    os.replace(temp, path)


class ButtonTravel:
    """Bind the press functional tag to the live articulation used by RoboDojo."""
    def __init__(self, manager):
        self.joints = {}
        self.errors = {}
        for label in BUTTONS:
            try:
                inst = manager.get_instance_name(env_idx=0, label=label)
                meta = manager.get_instance_metadata(env_idx=0, inst_name=inst)
                joint = meta["passive"]["functional"]["press"]["parent_joint"]
                if isinstance(joint, (list, tuple)) and len(joint) == 1:
                    joint = joint[0]
                if not isinstance(joint, str) or not joint:
                    raise ValueError("expected one named press joint")
                self.joints[label] = manager.get_scene_object(env_idx=0, inst_name=inst), joint
            except READ_ERRORS as exc:
                self.errors[label] = str(exc)

    def sample(self):
        data = {}
        for label in BUTTONS:
            if label not in self.joints:
                data[label] = {"missing": self.errors[label]}
                continue
            obj, joint = self.joints[label]
            try:
                info = obj.get_joint_info(joint)
                values = vector([info[k] for k in ("position", "lower", "upper")], 3)
                if values[2] <= values[1]:
                    raise ValueError("invalid prismatic travel limits")
                data[label] = {"joint": joint, **dict(zip(TRAVEL_FIELDS, values))}
            except READ_ERRORS as exc:
                data[label] = {"joint": joint, "missing": str(exc)}
        return data

    def columns(self):
        row = self.sample()
        return [row[label].get(key, np.nan) for label in BUTTONS for key in TRAVEL_FIELDS]


def bind_observation(root, step, obs_id, packet):
    """Join the actual first published RGB packet to the already frozen scene."""
    path = Path(root) / "private-task-instruments/scene.json"
    if not path.exists():
        return
    doc = json.loads(path.read_text())
    rel = f"public/observations/{obs_id}/packet.json"
    doc["first_observation"] = {
        "obs_id": obs_id, "physics_step": step, "packet": rel,
        "packet_sha256": file_info(Path(root) / rel)["sha256"],
        "matches_scene_step": step == doc["physics_step"] and doc["same_step"],
        "cameras": sorted(packet.get("cameras", {})),
        "proprioception_field": "proprioception",
    }
    write_json(path, doc)


def stage_actors(stage, path):
    from pxr import Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(path)
    if not root or not root.IsValid():
        raise ValueError(f"missing stage root: {path}")
    bodies, colliders, surface_velocity = [], [], []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        ident = str(prim.GetPath())
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies.append(ident)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders.append(ident)
        if any("SurfaceVelocity" in schema for schema in prim.GetAppliedSchemas()):
            surface_velocity.append(ident)
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root), dtype=float)
    scale = vector(np.linalg.norm(matrix[:3, :3], axis=1), 3)
    return {"rigid_bodies": bodies, "colliders": colliders, "surface_velocity_prims": surface_velocity,
            "scale_xyz": scale}


def capture_scene(run, env, task, clock, stage, mesh_fn, fixed_fn, robots, *, buttons=None, marker=None):
    if task not in TASKS:
        return
    root = Path(run) / "private-task-instruments"
    root.mkdir(mode=0o700, exist_ok=True)
    manager = env.scene_manager.layout_manager
    step = int(clock())
    scene = {"schema": "zrh.host-task-instruments.v1", "task": task, "physics_step": step,
             "objects": {}, "first_observation": None, "missing": {},
             "pose_frame": "env_0 axes, metres, wxyz; fixed_world_pose is in USD stage world",
             "mesh_frame": "local rigid root, metres, instance scale already applied; visible default/render",
             "button_sample": buttons.sample() if buttons is not None else None}
    if marker:
        marker(scene, "task_instruments")
    try:
        origin = vector(env.scene_manager.env_origins[0], 3)
        scene["env_origin_world_m"] = origin
    except READ_ERRORS as exc:
        origin = None
        scene["missing"]["env_origin_world_m"] = str(exc)
    try:
        scene["layout_manager_table_height_m"] = vector([manager.table_info[0]["height"]], 1)[0]
        scene["table_height_source"] = "loaded table default_pos.z + scale.z/2 (not a contact measurement)"
    except READ_ERRORS as exc:
        scene["missing"]["table_height"] = str(exc)
    scene["arms"] = {}
    for arm, robot in robots.items():
        try:
            index = env.robot_manager.robot_list.index(robot)
            path = f"/World/envs/env_0/robot{index}"
            stage_paths = stage_actors(stage, path)
            fingers = [p for p in stage_paths["rigid_bodies"]
                       if p.rsplit("/", 1)[-1] in {"gripper_left", "gripper_right", "link7", "link8"}]
            scene["arms"][arm] = {"root": path, "finger_actor_paths": fingers}
        except READ_ERRORS as exc:
            scene["missing"][arm + "_actor_paths"] = str(exc)
    if task == "match_and_pick_from_conveyor":
        try:
            instance = manager.get_instance_name(env_idx=0, label="target1")
            data = env.reward_manager.func_parser.pre_state[0][instance]["pose"]
            scene["native_target1_baseline_z_m"] = vector([data[2]], 1)[0]
            scene["native_target1_baseline_source"] = "reward_manager.func_parser.pre_state[0][target1 instance].pose[2]"
        except READ_ERRORS as exc:
            scene["missing"]["native_target1_baseline_z_m"] = str(exc)
    assets = {}

    def digest(path):
        key = str(path)
        if key not in assets:
            assets[key] = file_info(path)
        return assets[key]

    for kind, group in manager.object_records_by_type.items():
        for record in group.layout_records_by_env[0]:
            label = record.get("label")
            if not label or label.startswith("_") or label == "camera_stand":
                continue
            if not label.isidentifier() or label in scene["objects"]:
                raise ValueError(f"invalid or duplicate instance label: {label!r}")
            path = str(record["prim_path"])
            inst = record["inst_name"]
            row = {"prim_path": path, "inst_name": inst, "type": kind,
                   "category": record.get("category"), "category_idx": record.get("category_idx"),
                   "missing": {}}
            scene["objects"][label] = row
            try:
                row["layout_scale"] = vector(record["scale"], 3)
            except READ_ERRORS as exc:
                row["missing"]["layout_scale"] = str(exc)
            try:
                obj = manager.get_scene_object(env_idx=0, inst_name=inst)
            except READ_ERRORS as exc:
                obj = None
                row["missing"]["instance"] = str(exc)
            try:
                row["stage_actors"] = stage_actors(stage, path)
            except READ_ERRORS as exc:
                row["missing"]["stage_actors"] = str(exc)
            for name, file in (("source_usd", record.get("usd_path")), ("loaded_usd", getattr(obj, "usd_path", None))):
                try:
                    row[name] = digest(file)
                except READ_ERRORS as exc:
                    row["missing"][name] = str(exc)
            try:
                row["metadata"] = digest(Path(record["usd_path"]).with_name("metadata.json"))
            except READ_ERRORS as exc:
                row["missing"]["metadata"] = str(exc)
            try:
                if str(kind).lower() == "dynamic":
                    pos, q = obj.get_world_pose()
                    pos = np.asarray(vector(pos, 3)) - vector(origin, 3)
                else:
                    pos, q = manager.get_instance_pose(env_idx=0, label=label, relative=True)
                row["position_m"] = vector(pos, 3)
                row["orientation_wxyz"] = vector(q, 4)
            except READ_ERRORS as exc:
                row["missing"]["pose"] = str(exc)
            if str(kind).lower() == "geometry":
                try:
                    p = vector(fixed_fn(stage, path), 7)
                    row["fixed_world_pose"] = {"position_m": p[:3], "orientation_wxyz": [p[6], *p[3:6]]}
                except READ_ERRORS as exc:
                    row["missing"]["fixed_world_pose"] = str(exc)
            if task in MESH_TASKS and str(kind).lower() != "fluid":
                try:
                    tris = np.asarray(mesh_fn(stage, path), dtype=float)
                    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or not len(tris) or not np.isfinite(tris).all():
                        raise ValueError("missing or invalid visible triangles")
                    vertices, inverse = np.unique(tris.reshape(-1, 3) * 0.001, axis=0, return_inverse=True)
                    filename = f"mesh-{label}.npz"
                    np.savez_compressed(root / filename, vertices=vertices, faces=inverse.reshape(-1, 3).astype(np.int32))
                    row["mesh"] = {"file": filename, "sha256": file_info(root / filename)["sha256"]}
                except READ_ERRORS as exc:
                    row["missing"]["mesh"] = str(exc)
    scene["same_step"] = int(clock()) == step
    write_json(root / "scene.json", scene)

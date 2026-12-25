"""ZRH v0.6.1 private adapter for source-step, cross-version physical measurements."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from common_task_physics import ARMS, SCHEMA, TARGETS, TASKS, evaluate


def capture_scene(run, session):
    task = session.config["task"]
    if task not in TASKS:
        return
    import omni.usd
    from pxr import Usd, UsdPhysics, UsdGeom
    from egg_pose_audit import _rigid_world
    from formal_io import save
    from tube_evaluation import visible_mesh
    import private_marker

    dest = Path(run) / "private-common-physics"
    dest.mkdir(exist_ok=True, mode=0o700)
    stage = omni.usd.get_context().get_stage()
    lm = session.environment.scene_manager.layout_manager
    records = {
        r["label"]: r
        for group in lm.object_records_by_type.values()
        for r in group.layout_records_by_env[0]
        if r.get("label") and r.get("prim_path")
    }
    meta = {
        "schema": SCHEMA,
        "task": task,
        "actors": {},
        "meshes": {},
        "static_poses": {},
        "missing": {},
        "pose_order": "world xyz m + wxyz",
        "mesh_frame": "instance rigid frame, vertices m, baked instance scale",
    }
    for name in TASKS[task]:
        try:
            path = str(records[name]["prim_path"])
            meta["actors"][name] = path
            tris = visible_mesh(stage, path) * 0.001
            if not np.isfinite(tris).all():
                raise ValueError("nonfinite visible triangle")
            vertex, idx = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
            filename = "mesh-" + name + ".npz"
            np.savez_compressed(
                dest / filename,
                vertices=vertex,
                faces=idx.reshape(-1, 3).astype(np.int32),
            )
            meta["meshes"][name] = {
                "file": filename,
                "sha256": hashlib.sha256((dest / filename).read_bytes()).hexdigest(),
            }
            root = stage.GetPrimAtPath(path)
            inspected = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
            a = root.GetParent()
            while a and not a.IsPseudoRoot():
                inspected.append(a)
                a = a.GetParent()
            movable = any(
                n.HasAPI(UsdPhysics.ArticulationRootAPI)
                or (
                    n.HasAPI(UsdPhysics.RigidBodyAPI)
                    and UsdPhysics.RigidBodyAPI(n).GetRigidBodyEnabledAttr().Get()
                    is not False
                )
                or (
                    UsdGeom.Xformable(n)
                    and UsdGeom.Xformable(n).TransformMightBeTimeVarying()
                )
                for n in inspected
            )
            if not movable:
                rot, pos = _rigid_world(stage, path)
                q = rot.as_quat()
                meta["static_poses"][name] = [*pos, q[3], *q[:3]]
        except (IndexError, ValueError, KeyError, RuntimeError, OSError) as exc:
            meta["missing"][name] = str(exc)
    private_marker.tag(meta, "common_physics_binding")
    save(dest / "metadata.json", meta)


def _partner(path, labels):
    if path in labels:
        return labels[path]
    for root, label in labels.items():
        if path.startswith(root + "/"):
            return label
    parts = path.split("/")
    if "Table" in parts:
        return "table"
    for robot, side in (("robot0", "left"), ("robot1", "right")):
        if robot in parts:
            return side + (
                "_finger"
                if parts[-1] in ("gripper_left", "gripper_right", "link7", "link8")
                else "_arm"
            )
    return "other"


def load_inputs(run):
    run = Path(run)
    dest = run / "private-common-physics"
    meta = json.loads((dest / "metadata.json").read_text())
    task = meta["task"]
    names = TASKS[task]
    actors = {v: k for k, v in meta["actors"].items()}
    cfg = json.loads((run / "config.json").read_text())
    meshes = {}
    for name, md in meta["meshes"].items():
        file = dest / md["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != md["sha256"]:
            raise ValueError("visible mesh checksum mismatch: " + name)
        with np.load(file, allow_pickle=False) as z:
            meshes[name] = {key: z[key] for key in ("vertices", "faces")}
    steps = []
    poses = {k: [] for k in names}
    tcp = {a: [] for a in ARMS}
    opening = {a: [] for a in ARMS}
    with gzip.open(run / "private-physics.jsonl.gz", "rt") as reader:
        for line in reader:
            row = json.loads(line)
            steps.append(row["step"])
            objects = {o["label"]: o for o in row["blocks"]}
            for name in names:
                obj = objects.get(name)
                value = meta["static_poses"].get(name)
                if value is None and obj:
                    value = [*obj["position_m"], *obj["orientation_wxyz"]]
                poses[name].append(value if value is not None else [np.nan] * 7)
            hands = row["robot"].get("end_effectors", {})
            for arm in ARMS:
                hand = hands.get(arm, {})
                tcp[arm].append(hand.get("pose_xyz_xyzw", [np.nan] * 3)[:3])
                opening[arm].append(hand.get("gripper", np.nan))
    ix = {s: i for i, s in enumerate(steps)}
    n = len(steps)
    if len(ix) != n or n > 1 and not np.all(np.diff(steps) > 0):
        raise ValueError("duplicate or reversed pose source steps")
    partners = set(names) | {
        "table",
        "left_finger",
        "right_finger",
        "left_arm",
        "right_arm",
        "other",
    }
    available = np.zeros(n, dtype=bool)
    seen = set()
    loads = {
        obj: {k: np.zeros((n, 2)) for k in partners if k != obj}
        for obj in TARGETS[task]
    }
    source = run / "private-drive-diagnostics/source-contacts.jsonl.gz"
    if source.exists():
        with gzip.open(source, "rt") as reader:
            for line in reader:
                row = json.loads(line)
                if row["kind"] == "source_sample":
                    step = row["physics_step"]
                    if step in ix:
                        if step in seen:
                            raise ValueError("duplicate native read clock")
                        seen.add(step)
                        empty_cuda = (
                            str(cfg.get("physics_device")).startswith("cuda")
                            and row.get("native_header_count") == 0
                        )
                        available[ix[step]] = bool(
                            row.get("available")
                            and row.get("previous_step") == step - 1
                            and not empty_cuda
                        )
                    continue
                step = row.get("contact_event_physics_step")
                if row["kind"] != "contact" or step not in ix:
                    continue
                pair = [_partner(row[k], actors) for k in ("actor0", "actor1")]
                points = np.asarray(
                    [p["impulse"] for p in row["contacts"]], dtype=float
                )
                if not points.size:
                    continue
                if (
                    points.ndim != 2
                    or points.shape[1] != 3
                    or not np.isfinite(points).all()
                ):
                    raise ValueError("invalid native impulse vector")
                magnitude = float(np.linalg.norm(points, axis=1).sum())
                z = float(points[:, 2].sum())
                for i, obj in enumerate(pair):
                    partner = pair[1 - i]
                    if obj in loads and partner != obj:
                        loads[obj][partner][ix[step]] += (
                            z if i == 0 else -z,
                            magnitude,
                        )
    if any(name not in meta["actors"] for name in names):
        available[:] = False
    for target in loads.values():
        for array in target.values():
            array[~available] = np.nan
    data = {
        "steps": np.asarray(steps, int),
        "poses": {k: np.asarray(v, float).reshape(-1, 7) for k, v in poses.items()},
        "available": available,
        "tcp": {k: np.asarray(v, float).reshape(-1, 3) for k, v in tcp.items()},
        "opening": {k: np.asarray(v, float) for k, v in opening.items()},
        "loads": loads,
    }
    return meta, data, meshes


def evaluate_run(run):
    run = Path(run)
    try:
        meta, data, meshes = load_inputs(run)
        result = evaluate(meta["task"], data, meshes)
        result["capture_missing"] = meta["missing"]
        result["direct_native_steps"] = int(data["available"].sum())
    except (OSError, ValueError, EOFError, KeyError, RuntimeError, ImportError) as exc:
        result = {
            "schema": SCHEMA,
            "task": json.loads((run / "config.json").read_text()).get("task"),
            "passed": None,
            "state_passed": None,
            "missing": [str(exc)],
        }
    result["source_files"] = [
        "private-physics.jsonl.gz",
        "private-drive-diagnostics/source-contacts.jsonl.gz",
        "private-common-physics/metadata.json",
    ]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recompute the private cross-version physical task result"
    )
    parser.add_argument("run", type=Path)
    print(
        json.dumps(
            evaluate_run(parser.parse_args().run),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
    )

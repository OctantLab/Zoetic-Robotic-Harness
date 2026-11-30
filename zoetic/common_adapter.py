"""Normalize the v2 host recorder for the independent, cross-version physical verifier."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from . import common_task_physics as policy
from .raw_contacts import iter_records
from .storage import write_atomic, write_json_atomic
from .task_physics import FINGER_LINKS


def _partner(path, actors, arms):
    for name, root in actors.items():
        if path == root or path.startswith(root + "/"):
            return name
    for arm, root in arms.items():
        if path == root or path.startswith(root + "/"):
            return arm + ("_finger" if path.rsplit("/", 1)[-1] in FINGER_LINKS else "_arm")
    return "table" if "/Table/" in path else "other"


def inputs(task, rows, columns, records, actors, arms):
    idx = {name: i for i, name in enumerate(columns)}
    rows = np.empty((0, len(columns))) if rows is None else np.asarray(rows)
    if "action_phase" not in idx or "step_idx" not in idx:
        raise ValueError("action phase or native step missing")
    rows = rows[rows[:, idx["action_phase"]] == 1]
    ticks = rows[:, idx["step_idx"]]
    if not np.isfinite(ticks).all() or not np.equal(ticks, np.floor(ticks)).all() or np.any(np.diff(ticks) <= 0):
        raise ValueError("invalid native step sequence")
    steps = ticks.astype(np.int64)
    count = len(steps)

    def series(name):
        return rows[:, idx[name]] if name in idx else np.full(count, np.nan)

    names = policy.TASKS[task]
    targets = policy.TARGETS[task]
    partners = list(dict.fromkeys([*names, "table", "left_finger", "right_finger", "left_arm", "right_arm", "other"]))
    loads = {t: {p: np.zeros((count, 2)) for p in partners if p != t} for t in targets}
    available = np.zeros(count, dtype=bool)
    seen = np.zeros(count, dtype=bool)
    index = {int(step): i for i, step in enumerate(steps)}
    for record in records:
        if record.get("channel") != "direct":
            continue
        step = record.get("read_step")
        i = index.get(step)
        if i is None:
            continue
        if seen[i]:
            available[i] = False
            continue
        seen[i] = True
        if record.get("available") is not True or record.get("source_step") != step or record.get("action_phase") != 1:
            continue
        available[i] = True
        for header in record["headers"]:
            paths = header["paths"]
            a, b = (_partner(paths[key], actors, arms) for key in ("actor0", "actor1"))
            if (a not in loads and b not in loads) or a == b:
                continue
            points = header["contacts"]
            if not points:
                continue
            impulses = np.asarray([p["impulse"] for p in points], dtype=np.float64)
            if impulses.shape != (len(points), 3) or not np.isfinite(impulses).all():
                available[i] = False
                continue
            z = impulses[:, 2].sum()
            total = np.linalg.norm(impulses, axis=1).sum()
            for t, p, sign in ((a, b, 1), (b, a, -1)):
                if t in loads:
                    loads[t][p if p in loads[t] else "other"][i] += (sign*z, total)
    if set(names) - set(actors) or set(policy.ARMS) - set(arms):
        available[:] = False
    available &= series("direct_buffer_available") == 1
    for pairs in loads.values():
        for pair in pairs.values():
            pair[~available] = np.nan
    return {
        "steps": steps, "available": available,
        "poses": {t: np.column_stack([series(t+"__"+q) for q in ("x", "y", "z", "qw", "qx", "qy", "qz")]) for t in names},
        "opening": {a: series(a+"_gripper") for a in policy.ARMS},
        "tcp": {a: np.column_stack([series(a+"_tcp_"+q) for q in "xyz"]) for a in policy.ARMS},
        "loads": loads,
    }


def _save_arrays(path, arrays):
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    payload = buffer.getvalue()
    write_atomic(path, payload, mode=0o600)
    return sha256(payload).hexdigest()


def record(run, task, rows, columns, meshes, actors, arms, raw):
    root = Path(run)/"private-common-physics"
    root.mkdir(mode=0o700, exist_ok=True)
    result = {"schema": policy.SCHEMA, "task": task, "passed": None, "state_passed": None, "missing": []}
    try:
        raw.flush()
        data = inputs(task, rows, columns, iter_records(raw.root), actors, arms)
        fields = {key: data[key] for key in ("steps", "available")}
        for kind in ("poses", "tcp", "opening"):
            fields.update({kind+"."+key: value for key, value in data[kind].items()})
        fields.update({"loads."+t+"."+p: v for t, pa in data["loads"].items() for p, v in pa.items()})
        digests = {"samples.npz": _save_arrays(root/"samples.npz", fields)}
        for label in policy.TASKS[task]:
            if label in meshes:
                name = label+".npz"
                digests[name] = _save_arrays(root/name, {k: meshes[label][k] for k in ("vertices", "faces")})
        result = policy.evaluate(task, data, meshes)
        result["inputs_sha256"] = digests
        result["direct_native_steps"] = int(np.count_nonzero(data["available"]))
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, ImportError, EOFError) as exc:
        result["missing"].append(f"native adapter: {exc}")
    result["verifier_sha256"] = {
        name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("common_task_physics.py", "common_coin_geometry.py")
    }
    write_json_atomic(root/"audit.json", result)
    return result

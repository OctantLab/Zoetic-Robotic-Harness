"""Private grasp/release events, using source-aligned native contacts and measured poses."""
import json
import math
from pathlib import Path

import numpy as np

EGGS = tuple(f"target{i}" for i in range(4))
ARMS = ("left", "right")


def empty_events():
    return {egg: {kind: {"verified": None, "source_steps": [], "evidence": []}
                  for kind in ("grasp", "release")} for egg in EGGS}


def collect_geometry(stage, records, visible_mesh, fixed_basket):
    labels = {r.get("label"): str(r["prim_path"]) for r in records if r.get("prim_path")}
    paths = {egg: labels[egg] for egg in EGGS if egg in labels}
    baskets = {p for p in labels.values() if "/egg_basket/" in p}
    baskets.update(str(r["prim_path"]) for r in records if "/egg_basket/" in str(r.get("prim_path")))
    meta = {"paths": paths, "rim_m": None, "radius_m": {}, "errors": {}}
    try:
        from scipy.spatial.transform import Rotation
        path, = baskets
        paths["basket"] = path
        pose = fixed_basket(stage, path)
        points = visible_mesh(stage, path).reshape(-1, 3)
        axis = Rotation.from_quat(pose[3:]).as_matrix()[2]
        meta["rim_m"] = float(pose[2] + .001 * np.max(points @ axis))
    except Exception as exc:
        meta["errors"]["basket"] = repr(exc)
    for egg in EGGS:
        try:
            v = visible_mesh(stage, paths[egg]).reshape(-1, 3)
            meta["radius_m"][egg] = float(.001 * np.linalg.norm(v, axis=1).max())
        except Exception as exc:
            meta["errors"][egg] = repr(exc)
    return meta


def label(path, paths):
    for name, base in paths.items():
        if path == base or path.startswith(base + "/"):
            return name
    parts = path.split("/")
    for arm, robot in zip(ARMS, ("robot0", "robot1")):
        if robot in parts and parts[-1] in ("gripper_left", "gripper_right"):
            return arm + "/" + parts[-1]
    return None


def add_pair(loads, paths, first, second, points):
    a, b = label(first, paths), label(second, paths)
    if b in EGGS:
        a, b = b, a
    if a not in EGGS or b is None or b in EGGS:
        return
    total = sum(math.hypot(*p["impulse"]) for p in points)
    if not math.isfinite(total):
        raise ValueError("nonfinite native impulse")
    loads[a, b] = loads.get((a, b), 0.) + total
    for point in points:
        gap = point.get("separation_m", point.get("separation"))
        if gap is None or not math.isfinite(gap) or gap <= 0:
            loads[a, b, "touching_or_unknown"] = True


def evaluate(frames, native, meta):
    events = empty_events()
    origins, candidates, held, last = {}, {}, {}, {}
    previous = None
    for step, poses, hands in frames:
        loads = native.get(step)
        if previous != step - 1 or loads is None:
            candidates.clear()
            held.clear()
            last.clear()
            origins.clear()
        previous = step
        if loads is None:
            continue
        for egg in EGGS:
            p = np.asarray(poses.get(egg), dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all():
                held.pop(egg, None)
                for arm in ARMS:
                    candidates.pop((egg, arm), None)
                continue
            if loads.get((egg, "basket"), 0.) > 0:
                origins[egg] = step
            for arm in ARMS:
                key = egg, arm
                hand = np.asarray(hands.get(arm), dtype=float)
                if hand.shape != (4,) or not np.isfinite(hand).all():
                    candidates.pop(key, None)
                    if held.get(egg) == arm:
                        held.pop(egg)
                    continue
                tcp, opening = hand[:3], float(hand[3])
                force = [loads.get((egg, arm + "/gripper_" + side), 0.) for side in ARMS]
                if min(force) > 0:
                    first, start, wrist = candidates.setdefault(key, (step, p.copy(), tcp.copy()))
                    travel = float(np.linalg.norm(p - start))
                    mismatch = float(np.linalg.norm((p - start) - (tcp - wrist)))
                    rim, radius = meta.get("rim_m"), meta.get("radius_m", {}).get(egg)
                    clear = float(p[2] - radius - rim) if radius is not None and rim is not None else None
                    if (egg not in held and egg in origins and clear is not None and clear > 0
                            and step > first and travel >= .005 and mismatch <= min(.008, travel * .5)):
                        witness = {"arm": arm, "basket_contact_step": origins[egg], "bilateral_step": first,
                                   "source_step": step, "shell_clearance_lower_bound_m": clear,
                                   "travel_m": travel, "follow_error_m": mismatch, "finger_impulses_Ns": force}
                        item = events[egg]["grasp"]
                        item["verified"] = True
                        item["source_steps"].append(step)
                        item["evidence"].append(witness)
                        held[egg] = arm
                    if held.get(egg) == arm:
                        last[key] = step, p.copy(), tcp.copy(), opening
                    continue
                candidates.pop(key, None)
                if held.get(egg) != arm or max(force) > 0 or key not in last:
                    continue
                prior, old_p, old_tcp, closed = last[key]
                distance_gain = float(np.linalg.norm(p - tcp) - np.linalg.norm(old_p - old_tcp))
                separated = not any(loads.get((egg, arm + "/gripper_" + side, "touching_or_unknown"))
                                    for side in ARMS)
                if separated and opening - closed >= .1 and distance_gain >= .015:
                    item = events[egg]["release"]
                    item["verified"] = True
                    item["source_steps"].append(step)
                    item["evidence"].append({"arm": arm, "last_bilateral_step": prior, "source_step": step,
                                             "opening_before": closed, "opening_after": opening, "both_native_contacts_clear": True,
                                             "tcp_shell_center_distance_gain_m": distance_gain, "finger_impulses_Ns": force})
                    held.pop(egg)
                    last.pop(key)
    return events


def write_audit(run, events, error=None):
    root = Path(run) / "private-egg-events"
    root.mkdir(mode=0o700, exist_ok=True)
    payload = {"egg_events_only": True, "egg_events": events, "missing_reason": error}
    (root / "audit.json").write_text(json.dumps(payload, allow_nan=False))
    return payload


def summarize(rec, run):
    path = Path(run) / "private-egg-events/audit.json"
    payload = json.loads(path.read_text()) if path.is_file() else {}
    events = payload.get("egg_events", empty_events())
    rec.stats.update(egg_events_only=True, egg_events=events)
    if path.is_file():
        rec.result["physical_evidence_ids"].append(rec.ref("private-egg-events/audit.json"))
    meta = path.with_name("geometry.json")
    if meta.is_file():
        rec.ref("private-egg-events/geometry.json")
    for source in ("private-physics.jsonl.gz", "private-drive-diagnostics/source-contacts.jsonl.gz",
                   "private-native-contacts/contacts.jsonl.gz", "private-native-contacts/members.jsonl"):
        if (Path(run) / source).is_file():
            rec.ref(source)
    for key in ("original_reward", "physical_goal_met", "within_original_limit", "without_arms_home_met"):
        rec.result[key] = None
    findings = rec.stats.setdefault("findings", [])
    for egg, item in events.items():
        def describe(kind):
            event = item[kind]
            return "源步 " + "、".join(map(str, event["source_steps"])) if event["verified"] else "未知"
        findings.append(f"{egg} 抓取{describe('grasp')}，释放{describe('release')}。")
    for kind, title in (("grasp", "抓取"), ("release", "释放")):
        count = sum(item[kind]["verified"] is True for item in events.values())
        findings.append(f"{title}有实证 {count}/4 颗，未知 {4-count}/4 颗。")


def initialization_steps(env, render=False):
    """Preserve native reset elapsed physics without sampling placement conditions."""
    for _ in range(300):
        env.sim_step(render=render)
    return True, []

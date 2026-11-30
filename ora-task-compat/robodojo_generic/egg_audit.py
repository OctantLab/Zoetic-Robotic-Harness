"""M11 read-only, reproducible contact and placement audit for fill_egg_holder.

Input poses and native contacts are joined only on a verified post-integration
physics clock. All distances are metres unless explicitly labelled otherwise.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from isaac_storage import atomic_write_text, require_data_path

EGGS = tuple(f"target{i}" for i in range(4))
DT = .004
REST_STEPS = 250
REST_DRIFT = .002
RETREAT_GAIN = .015
FOLLOW_DISTANCE = .015
FOLLOW_ERROR = .005
CARRY_STEPS = 25


def dump(path, value):
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, allow_nan=False), mode=0o600)


def read(path):
    return json.loads(path.read_text())


class Prefix(io.RawIOBase):
    """Freeze a gzip reader at a published, flushed member boundary."""
    def __init__(self, stream, size):
        self.stream, self.remaining = stream, size

    def read(self, n=-1):
        n = self.remaining if n < 0 else min(n, self.remaining)
        data = self.stream.read(n)
        self.remaining -= len(data)
        if not data and n:
            raise EOFError("published archive was truncated")
        return data


def rows(path, size=None, start=0):
    with path.open("rb") as handle:
        handle.seek(start)
        stream = Prefix(handle, size - start) if size is not None else handle
        with gzip.GzipFile(fileobj=stream) as gz:
            for line in gz:
                yield json.loads(line)


def snapshot(run, final):
    audit = run / "private-egg-audit"
    native = run / "private-drive-diagnostics"
    streams = {name: (native / name).stat().st_size for name in
               ("source-contacts.jsonl.gz", "physics.jsonl.gz") if (native / name).is_file()}
    return {"final": bool(final), "streams": streams,
            "poses": sorted(p.name for p in audit.glob("poses-*.jsonl.gz"))}


def calibration_path(path):
    resolved = require_data_path(path)
    if any(part.startswith("private-cli-home") for part in resolved.parts):
        raise ValueError("CLI state cannot be a calibration artifact")
    return resolved


def calibrated_threshold(audit, metadata, calibration=None):
    """Use a bench receipt only when its archived measurements and scope match."""
    path = calibration or (audit / "noise-calibration.json")
    if not path.exists():
        return None, "no matched unloaded/loaded bench receipt"
    try:
        receipt = read(path)
        if not metadata.get("calibration_scope") or receipt["scope"] != metadata["calibration_scope"]:
            raise ValueError("device, robot or contact acquisition scope differs")
        scope = receipt["scope"]
        if not scope.get("robot") or not scope.get("physics_device") or scope.get("finger_profile_applied") is None:
            raise ValueError("missing device, robot or applied collision profile identity")
        samples = []
        run_ids = set()
        for phase in ("unloaded", "loaded"):
            trial = receipt[phase]
            source = calibration_path(trial["path"])
            raw = source.read_bytes()
            if hashlib.sha256(raw).hexdigest() != trial["sha256"]:
                raise ValueError("calibration evidence hash differs")
            data = json.loads(raw)
            if data["phase"] != phase or data["scope"] != receipt["scope"] or data["fixture_verified"] is not True:
                raise ValueError("fixture observation or scope unavailable")
            run_ids.add(data["run_id"])
            values = data.get("net_impulse_Ns_by_finger")
            if values is None:
                values = {data["finger"]: data["net_impulse_Ns"]}
            accepted = {f"robot{arm}/gripper_{side}" for arm in (0,1) for side in ("left","right")}
            if not values or not set(values).issubset(accepted):
                raise ValueError("bench did not identify the measured finger")
            for v in values.values():
                if not v or not all(type(x) in (float,int) and math.isfinite(x) and x >= 0 for x in v):
                    raise ValueError("invalid bench impulses")
            samples.append(values)
        if len(run_ids) != 2:
            raise ValueError("distinct loaded and unloaded bench trials required")
        ceilings = {f:max(samples[0][f]) for f in samples[0].keys() & samples[1].keys()
                    if min(samples[1][f]) > max(samples[0][f])}
        if not ceilings:
            raise ValueError("no finger separates noise from imposed load")
        return ceilings, None
    except (ValueError, KeyError, OSError, TypeError, RuntimeError, AttributeError) as exc:
        return None, str(exc)


def contacts(stream, actors, source=True, cuda=False, state=None):
    if state is None:
        state = {}
    labels = {path: name for name, path in actors.items()}
    events, coverage = state.setdefault("events", {}), state.setdefault("coverage", {})
    callbacks = state.setdefault("callbacks", [])
    for n, row in enumerate(stream, state.get("lines",0)+1):
        state["lines"] = n
        if row.get("kind") == "source_sample" and source:
            s = row["physics_step"]
            verified_device_read = not cuda or (row.get("native_header_count") or 0) > 0
            coverage[s] = s not in coverage and row.get("available") is True and row.get("previous_step") == s - 1 and verified_device_read
        if row.get("kind") != "contact":
            continue
        a, b = labels.get(row.get("actor0")), labels.get(row.get("actor1"))
        if a not in EGGS and b not in EGGS:
            continue
        sign = 1 if a in EGGS else -1
        egg, other = (a, b) if sign == 1 else (b, a)
        other = other or "other"
        step = row.get("contact_event_physics_step")
        if not source:
            # Callback batches can represent different steps. Keep each header separate.
            net = tuple(sum(sign * p["impulse"][i] for p in row["contacts"]) for i in range(3))
            if "gripper_" in other and math.hypot(*net) > 0:
                callbacks.append({"egg": egg, "finger": other, "source_step": step,
                                  "delivery_step": row.get("callback_delivery_physics_clock"),
                                  "impulse_Ns": math.hypot(*net), "line": n, "action_id":row.get("action_id"),
                                  "action_association":row.get("action_association")})
            continue
        if type(step) is not int:
            continue
        pairs = [(egg, other, sign)]
        if a in EGGS and b in EGGS:
            pairs.append((b, a, -1))
        for subject, counterparty, direction in pairs:
            e = events.setdefault((step, subject, counterparty), {
                "v": [0., 0., 0.], "sum_magnitudes_Ns":0., "min_sep":None, "lines":[], "segment_ids":set()})
            e["lines"].append(n)
            if row.get("action_id") is not None:
                e["segment_ids"].add(str(row["action_id"]))
            for point in row["contacts"]:
                impulse = point["impulse"]
                if len(impulse) != 3 or not all(math.isfinite(v) for v in impulse):
                    raise ValueError("invalid impulse in source archive")
                e["sum_magnitudes_Ns"] += math.hypot(*impulse)
                for i, val in enumerate(impulse):
                    e["v"][i] += direction * val
                sep = point.get("separation_m")
                if sep is not None:
                    e["min_sep"] = sep if e["min_sep"] is None else min(e["min_sep"], sep)
    return events, coverage, callbacks


def publication_id(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:32]


@lru_cache(maxsize=2048)
def _visible(audit, step, pose_text, finger, egg):
    from egg_pose_audit import visible_result
    return visible_result(audit, json.loads(pose_text), finger, egg)


def contact_report(audit, poses, actors, events, coverage, thresholds, exact, findings):
    actions = defaultdict(list)
    for s, p in poses.items():
        actions[p["action_id"]].append(s)
    fingers = sorted(a for a in actors if "gripper_" in a)
    result = []
    for aid, steps in actions.items():
        steps.sort()
        complete = all(coverage.get(s) for s in steps) and len(steps) == steps[-1] - steps[0] + 1
        for egg in EGGS:
            for finger in fingers:
                threshold = (thresholds or {}).get(finger)
                samples = [(s, events[(s, egg, finger)]) for s in steps if (s, egg, finger) in events]
                positive = [(s, e) for s, e in samples if math.hypot(*e["v"]) > (threshold or 0)]
                row = {"egg": egg, "finger": finger, "action_id": aid, "coverage_complete": complete,
                       "step_range": [steps[0], steps[-1]], "covered_steps": sum(bool(coverage.get(s)) for s in steps),
                       "verdict": "证据不足", "first": None, "peak": None}
                if not positive:
                    if (complete and threshold is not None and egg in actors
                        and not any(e["sum_magnitudes_Ns"] > threshold for _,e in samples)):
                        row["verdict"] = "覆盖完整、未检测到传力"
                else:
                    if threshold is not None:
                        row["verdict"] = "已检测到传力"
                    for tag, (s, e) in (("first", positive[0]), ("peak", max(positive, key=lambda x: math.hypot(*x[1]["v"])))):
                        native = math.hypot(*e["v"])
                        geom = _visible(audit, s, json.dumps(poses[s]), finger, egg) if exact and coverage.get(s) else {}
                        row[tag] = {"source_step": s, "impulse_Ns": native, "collision_separation_m": e["min_sep"],
                                    "source_lines": e["lines"], "source_action_ids": sorted(e["segment_ids"]),
                                    "visible": geom, "calibrated": threshold is not None,
                                    "sum_point_magnitudes_Ns":e["sum_magnitudes_Ns"],
                                    "coverage_to_step":all(coverage.get(t) for t in range(steps[0], s+1))}
                        gap, depth = geom.get("gap_mm"), geom.get("penetration_lower_bound_mm")
                        if (gap is not None and gap > 0) or (depth is not None and depth > 0):
                            kind = "visible_intersection" if depth is not None and depth > 0 else "separated_surfaces"
                            if threshold is None:
                                kind = "uncalibrated_" + kind
                            key = publication_id(kind, egg, finger, aid, s)
                            findings[key] = {"id":key, "kind":kind, "actor":finger.replace("/", "."),
                                             "egg":egg, "source_step":s, "impulse_Ns":native,
                                             "action_id":str(aid).replace("/", ".") if aid is not None else None,
                                             "distance_m":None if gap is None else gap/1000.,
                                             "penetration_m":None if depth is None else depth/1000.,
                                             "separation_m":e["min_sep"]}
                            window = []
                            for stamp in range(max(steps[0],s-3),min(steps[-1],s+3)+1):
                                adjacent = events.get((stamp,egg,finger))
                                impulse = (math.hypot(*adjacent["v"]) if adjacent else 0.) if coverage.get(stamp) else None
                                window.append({"source_step":stamp,"impulse_Ns":impulse,
                                               "separation_m":adjacent["min_sep"] if adjacent else None})
                            findings[key]["trace"] = window
                result.append(row)
    return result


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


def midpoint(a, b):
    return tuple((x + y) / 2 for x, y in zip(a, b))


def egg_stability(egg, poses, actors, events, coverage, thresholds):
    """Follow acquisition, carrying, measured jaw opening and final support independently."""
    out = {"egg":egg, "lift_carry":None, "release":None, "withdrawal":None, "supported_stable":None,
           "socket_id":None, "stable":None, "tail_steps":REST_STEPS}
    if not poses or egg not in actors:
        return out
    steps = sorted(poses)
    last = steps[-1]
    thresholds = thresholds or {}
    fingers = [f for f in actors if f.endswith("/gripper_left")]
    def vector(s, other):
        return events.get((s, egg, other), {}).get("v", (0., 0., 0.))
    def point_load(s, other):
        event = events.get((s,egg,other), {})
        return event.get("sum_magnitudes_Ns", math.hypot(*vector(s,other)))
    for left in fingers:
        right = left.removesuffix("left") + "right"
        if left not in thresholds or right not in thresholds:
            continue
        carry_start = None
        for s in steps:
            p = poses[s]
            xyz = p["positions"]
            if any(k not in xyz for k in (egg, left, right)) or not coverage.get(s):
                carry_start = None
                continue
            mid = midpoint(xyz[left], xyz[right])
            aperture = math.dist(xyz[left], xyz[right])
            both = all(math.hypot(*vector(s,f)) > thresholds[f] for f in (left,right))
            if both and out["release"] is None:
                if carry_start is None or s != prev + 1:
                    carry_start, start_egg, start_mid = s, xyz[egg], mid
                prev = s
                clearance = (p.get("basket_clearance_m") or {}).get(egg)
                if (clearance is not None and clearance > 0 and s - carry_start >= CARRY_STEPS
                    and math.dist(xyz[egg], start_egg) >= FOLLOW_DISTANCE
                    and math.dist(difference(xyz[egg], start_egg), difference(mid, start_mid)) <= FOLLOW_ERROR):
                    out["lift_carry"] = {"first_step": carry_start, "verified_step":s, "finger":left}
                if out["lift_carry"] and out["lift_carry"]["finger"] == left:
                    gripping_width = aperture
            else:
                carry_start = None
                if not out["lift_carry"] or out["lift_carry"]["finger"] != left:
                    continue
                unloaded = all(math.hypot(*vector(s,f)) <= thresholds[f] for f in (left,right))
                if out["release"] is None and unloaded and aperture >= gripping_width + .002:
                    out["release"] = {"step":s, "jaw_origin_span_m":aperture}
                    release_distance = math.dist(mid, xyz[egg])
                if out["release"] and not out["withdrawal"] and math.dist(mid, xyz[egg]) >= release_distance + RETREAT_GAIN:
                    out["withdrawal"] = {"step":s, "distance_gain_m":math.dist(mid, xyz[egg]) - release_distance}
        if out["lift_carry"]:
            break
    tail = range(last - REST_STEPS + 1, last + 1)
    if not all(s in poses and egg in poses[s]["positions"] and coverage.get(s) for s in tail):
        return out
    positions = [poses[s]["positions"][egg] for s in tail]
    # Diameter upper bound, and directly observed displacement lower bound.
    span = [max(p[i] for p in positions) - min(p[i] for p in positions) for i in range(3)]
    out["drift_upper_m"] = math.hypot(*span)
    out["drift_lower_m"] = max(span)
    supports = [s for s in tail if vector(s, "tray")[2] > 0]
    out["upward_support_steps"] = len(supports)
    hands = [f for f in actors if "gripper_" in f]
    no_hand = bool(hands) and all(f in thresholds and point_load(s,f) <= thresholds[f] for s in tail for f in hands)
    seated = [(poses[s].get("seating") or {}).get(egg) or {} for s in tail]
    slots = {x.get("socket_id") for x in seated}
    if len(slots) == 1 and None not in slots and all(x.get("inside") is True for x in seated):
        out["socket_id"] = next(iter(slots))
    if out["drift_lower_m"] > REST_DRIFT or any(x.get("inside") is False for x in seated):
        out["supported_stable"] = out["stable"] = False
    elif ("tray" in actors and len(supports) >= .95 * REST_STEPS and out["drift_upper_m"] <= REST_DRIFT
          and no_hand and out["socket_id"] is not None and not any(point_load(s,k) > 0
              for s in tail for k in ("basket","lid","other", *EGGS))):
        out["supported_stable"] = True
        if out["withdrawal"] and out["withdrawal"]["step"] < tail.start:
            out["stable"] = True
    return out


def build(run, snap, calibration=None, state=None):
    audit = run / "private-egg-audit"
    native = run / "private-drive-diagnostics"
    metadata = read(audit/"metadata.json") if (audit/"metadata.json").exists() else {}
    actors = metadata.get("actors", {})
    if state is None:
        state = {}
    poses = state.setdefault("poses", {})
    committed = state.setdefault("chunks", set())
    if not committed.issubset(snap["poses"]):
        raise ValueError("published pose inventory shrank")
    for name in snap["poses"]:
        if name in committed:
            continue
        if Path(name).name != name or not name.startswith("poses-"):
            raise ValueError("invalid pose chunk name")
        for p in rows(audit/name):
            if p["step"] in poses:
                raise ValueError("duplicate pose timestamp")
            poses[p["step"]] = p
        committed.add(name)

    def scan(name, direct):
        stream = state.setdefault(name, {})
        end, start = snap["streams"].get(name, 0), stream.get("bytes", 0)
        if end < start:
            raise ValueError("published contact archive shrank")
        inc = rows(native/name, end, start) if end > start else ()
        result = contacts(inc, actors, source=direct, cuda=cuda, state=stream)
        stream["bytes"] = end
        return result

    cuda = str(metadata.get("calibration_scope", {}).get("physics_device")).startswith("cuda")
    events, coverage, _ = scan("source-contacts.jsonl.gz", True)
    source_ok = bool(poses) and all(coverage.get(s) and p.get("source_step") == s for s,p in poses.items())
    callbacks = []
    if not source_ok:
        _, _, callbacks = scan("physics.jsonl.gz", False)
    thresholds, calibration_error = calibrated_threshold(audit, metadata, calibration)
    exact = metadata.get("sampling_phase") == "post_native_sim_step"
    coverage = {s: ok and (s not in poses or poses[s].get("source_step") == s) for s, ok in coverage.items()}
    source_ok = bool(poses) and all(coverage.get(s) for s in poses)
    findings = {}
    unmatched = []
    for (s, egg, other), e in events.items():
        if s not in poses and "gripper_" in other and math.hypot(*e["v"]) > 0:
            unmatched.append({"egg":egg,"finger":other,"source_step":s,"source_lines":e["lines"],
                              "impulse_Ns":math.hypot(*e["v"]),"source_action_ids":sorted(e["segment_ids"])})
    for cb in callbacks:
        threshold = (thresholds or {}).get(cb["finger"])
        cb["verdict"] = "已检测到传力" if threshold is not None and cb["impulse_Ns"] > threshold else "证据不足"
        cb["source_step_known"] = cb["source_step"] is not None
    verified = contact_report(audit, poses, actors, events, coverage, thresholds, exact, findings)
    outcomes = [egg_stability(egg, poses, actors, events, coverage, thresholds) for egg in EGGS] if exact else [
        {"egg":egg, "stable":None} for egg in EGGS]
    completion_path = native / "completion.json"
    native_closed = read(completion_path).get("complete") is True if completion_path.exists() else False
    if snap["final"] and not native_closed:
        for pair in verified:
            if pair["verdict"] == "覆盖完整、未检测到传力":
                pair["verdict"] = "证据不足"
    required_hands = {f"robot{i}/gripper_{side}" for i in (0,1) for side in ("left","right")}
    if not required_hands.issubset(actors) or (snap["final"] and not native_closed):
        for row in outcomes:
            if row["stable"] is True:
                row["stable"] = None
    if not snap["final"]:
        for row in outcomes:
            row["stable"] = None
    if snap["final"]:
        for row in outcomes:
            if row["stable"] is not True:
                kind = "placement_unstable" if row["stable"] is False else "placement_evidence_missing"
                key = publication_id(kind, row["egg"])
                findings[key] = {"id":key, "kind":kind, "egg":row["egg"], "stable":row["stable"],
                                 "last_step":max(poses, default=None), "displacement_m":row.get("drift_lower_m")}
    last = poses.get(max(poses, default=None), {})
    ratio = last.get("lid_closed_ratio") if exact and last.get("source_step") == last.get("step") else None
    statuses = [row["stable"] for row in outcomes]
    all_stable = None
    if False in statuses:
        all_stable = False
    elif all(s is True for s in statuses):
        all_stable = len({row["socket_id"] for row in outcomes}) == len(EGGS)
    from egg_pair_tensor import observe
    def tensor_geometry(step, actor, egg):
        pose = poses[step]
        fields = ("step", "source_step", "sampling_phase", "positions", "orientations_xyzw")
        return _visible(audit, step, json.dumps({k:pose.get(k) for k in fields}), actor, egg)
    tensor = observe(metadata.get("gpu_pair_tensor"), poses, tensor_geometry, publication_id, findings)
    return {"gpu_pair_tensor":tensor,
            "schema":1, "final":snap["final"], "run_id":run.name, "source":snap, "actors":actors,
            "noise_receipt_sha256":(hashlib.sha256((calibration or (audit/"noise-calibration.json")).read_bytes()).hexdigest()
                                      if (calibration or (audit/"noise-calibration.json")).is_file() else None),
            "exact_poststep_poses":exact, "native_source_and_pose_coverage":source_ok, "pose_steps":len(poses),
            "native_archive_close_verified":native_closed, "native_markers":len(coverage), "noise_ceiling_by_finger_Ns":thresholds, "calibration_error":calibration_error,
            "pairs":verified, "source_contacts_without_pose":unmatched, "callback_only_or_partial":callbacks,
            "four_eggs":outcomes, "all_four_separate_and_stable":all_stable,
            "lid":{"ratio":ratio, "closed":None if ratio is None else ratio >= .9},
            "criteria":{"control_dt_s":DT, "rest_s":DT*REST_STEPS,"drift_limit_m":REST_DRIFT,
                        "upward_support_fraction":.95,"measured_opening_gain_m":.002,
                        "retreat_distance_gain_m":RETREAT_GAIN,"carry_distance_m":FOLLOW_DISTANCE,
                        "carry_error_m":FOLLOW_ERROR,"carry_steps":CARRY_STEPS},
            "findings":list(findings.values())}



def drain_child(process, role, status_path, idle_limit_s=600, interval_s=5):
    """Bound stalled host work. A live native model process has no deadline."""
    import psutil
    import subprocess
    import time

    last_activity = time.monotonic()
    previous = None
    previous_state = None
    while True:
        try:
            return process.wait(timeout=interval_s), None
        except subprocess.TimeoutExpired:
            pass
        try:
            parent = psutil.Process(process.pid)
            children = parent.children(recursive=True)
            processes = [parent, *children]
            active_cli = role == "reviewer" and any(
                child.name() in {"codex", "native-codex"} and child.status() != psutil.STATUS_ZOMBIE
                for child in children)
            fingerprint = tuple((child.pid, child.cpu_times()[:2]) for child in processes)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            # A namespace permission error cannot establish that a model call is idle.
            if previous_state != "process_activity_unobservable":
                previous_state = "process_activity_unobservable"
                dump(status_path, {"role": role, "state": previous_state, "pid": process.pid})
            continue
        state = "native_model_active_without_deadline" if active_cli else "draining_host_work"
        if state != previous_state:
            dump(status_path, {"role": role, "state": state, "pid": process.pid})
            previous_state = state
        now = time.monotonic()
        if active_cli or fingerprint != previous:
            previous, last_activity = fingerprint, now
            continue
        if now - last_activity < idle_limit_s:
            continue
        reason = f"{role} had no live model subprocess or process CPU progress for {idle_limit_s}s"
        dump(status_path, {"role": role, "state": "idle_host_process_failed", "reason": reason})
        for child in reversed(children):
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        process.terminate()
        try:
            code = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        _, remaining = psutil.wait_procs(children, timeout=5)
        for child in remaining:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        return code, reason


class LiveEggAudit:
    """Keep the private diagnosis independent from the robot and its model."""
    def __init__(self, run, session, host, active):
        from egg_pose_audit import EggPoseAudit
        self.run, self.host = run, host
        self.root = run / "private-egg-audit"
        self.root.mkdir(mode=0o700, exist_ok=True)
        self.worker = self.reviewer = None
        self.review = session.config.get("egg_anomaly_review", False)
        self.pose = EggPoseAudit(run, session, host, active)

    def start_process(self, script, logfile):
        import os
        import subprocess
        with (self.root/logfile).open("ab") as output:
            return subprocess.Popen([sys.executable, "-B", str(script), str(self.run),
                                     "--watch", "--parent", str(os.getpid())],
                                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True)

    def publish(self, final=False):
        if final:
            self.pose.close()
        else:
            self.pose.flush()
            self.host.flush_diagnostics()
        import private_marker
        checkpoint = private_marker.tag(snapshot(self.run, final), "egg_audit")
        dump(self.root/"checkpoint.json", checkpoint)
        if self.worker is None or self.worker.poll() is not None:
            self.worker = self.start_process(Path(__file__), "detector.log")
        if self.review and (self.reviewer is None or self.reviewer.poll() is not None):
            cli = Path(__file__).resolve().parents[1] / "tools/egg_anomaly_review.py"
            self.reviewer = self.start_process(cli, "reviewer.log")
        if final:
            status_path = self.root / "drain-status.json"
            detector_code, detector_error = drain_child(self.worker, "detector", status_path)
            if detector_code and self.reviewer is not None and self.reviewer.poll() is None:
                # Let any in-flight native CLI finish before the watch process exits.
                dump(self.root / "status.json", {"final": True, "ok": False,
                                                 "error": f"detector exit {detector_code}"})
            reviewer_code, reviewer_error = (drain_child(self.reviewer, "reviewer", status_path)
                                             if self.reviewer is not None else (None, None))
            self.shutdown = {"detector_exit_code": detector_code, "reviewer_exit_code": reviewer_code,
                             "reviewer_requested": self.review, "detector_error": detector_error,
                             "reviewer_error": reviewer_error}
            if detector_code or reviewer_code or detector_error or reviewer_error:
                raise RuntimeError(f"egg audit shutdown failed: {self.shutdown}")

def main():
    import time
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--calibration", type=Path, help="checked bench receipt for a separate offline review")
    parser.add_argument("--output", type=Path, help="new offline report path inside Test; preserve the original audit")
    parser.add_argument("--watch", action="store_true", help="follow atomically published host checkpoints")
    parser.add_argument("--parent", type=int, help="stop watching if the owning simulator exits")
    args = parser.parse_args()
    run = require_data_path(args.run)
    if args.calibration and not args.output:
        parser.error("specify --output for a separately calibrated review")
    calibration = calibration_path(args.calibration) if args.calibration else None
    if args.output and args.watch:
        parser.error("offline --output cannot watch a live run")
    audit = run / "private-egg-audit"
    audit.mkdir(mode=0o700, exist_ok=True)
    last = None
    state = {}
    while True:
        checkpoint = audit / "checkpoint.json"
        snap = read(checkpoint) if checkpoint.exists() else None
        if snap is None and not args.watch:
            if not (run/"private-drive-diagnostics/completion.json").exists():
                parser.error("open simulation needs a published checkpoint")
            snap = snapshot(run, True)
        if snap is not None and snap != last:
            try:
                report = build(run, snap, calibration, state)
                if args.output:
                    out = require_data_path(args.output)
                    if out.exists() or out.parent == audit:
                        raise FileExistsError("offline review requires a new path outside the original audit")
                    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    dump(out, report)
                    return
                if "private_marker" in snap:
                    report["private_marker"] = snap["private_marker"]
                dump(audit/"audit.json", report)
                packet = {"final":snap["final"], "findings":report["findings"]}
                key = publication_id(snap)
                batches = audit/"batches"
                batches.mkdir(mode=0o700, exist_ok=True)
                dump(batches/(key+".json"), packet)
                dump(audit/"status.json", {"ok":True,"final":snap["final"],"batch":key})
            except Exception as exc:
                # A failed checksum or parse may have updated part of the cache.
                # Reconstruct the next snapshot from committed source bytes.
                state = {}
                if args.output:
                    raise
                dump(audit/"status.json", {"ok":False,"final":snap["final"],"error":repr(exc)})
                if snap["final"] or not args.watch:
                    raise
            last = snap
        if not args.watch or (snap and snap["final"]):
            return
        if args.parent and not Path(f"/proc/{args.parent}").exists():
            return
        time.sleep(1)


if __name__ == "__main__":
    main()

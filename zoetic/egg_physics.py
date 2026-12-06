"""Host-private fill_egg_holder recorder. Poses come from the post-step native tensor views."""

import gzip
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .egg_geometry import (
    _fixed_basket,
    array,
    seat_at_plane,
    socket_contours,
    visible_mesh,
)
from .task_physics import conjunction

EGGS = tuple(f"target{i}" for i in range(4))
FINGERS = tuple(f"robot{i}/gripper_{side}" for i in range(2) for side in ("left", "right"))
REST = 250


class EggRecorder:
    def __init__(self, directory, stage, simulation, records, device, robot, receipt=None):
        self.root = Path(directory) / "private-egg-audit"
        self.root.mkdir(mode=0o700)
        self.paths, self.views, self.surfaces, self.errors = {}, [], {}, {}
        self.hinge = self.basket = self.sockets = None
        by_label = {r.get("label"): str(r["prim_path"]) for r in records if r.get("prim_path")}
        for egg in EGGS:
            try:
                path = by_label[egg]
                view = simulation.create_rigid_body_view(path)
                if view.count != 1:
                    raise ValueError("expected one rigid egg")
                self.views.append((view, {egg: None}))
                self.paths[egg] = path
            except Exception as exc:
                self.errors[egg] = repr(exc)
        for group in ("egg_holder", "robot0", "robot1"):
            try:
                path = by_label[group] if group == "egg_holder" else "/World/envs/env_0/" + group + "/Geometry"
                view = simulation.create_articulation_view(path)
                if view.count != 1:
                    raise ValueError("expected one articulation")
                names = list(view.shared_metatype.link_names)
                if group == "egg_holder":
                    links = {"tray": names.index("E_body_5"), "lid": names.index("E_lid_25")}
                    if view.max_dofs == 1:
                        lo, hi = array(view.get_dof_limits())[0, 0]
                        if np.isfinite([lo, hi]).all() and hi > lo:
                            self.hinge = (view, float(lo), float(hi))
                else:
                    links = {f"{group}/{side}": names.index(side) for side in ("gripper_left", "gripper_right")}
                self.views.append((view, links))
                self.paths.update({key: str(view.link_paths[0][idx]) for key, idx in links.items()})
            except Exception as exc:
                self.errors[group] = repr(exc)
        try:
            baskets = {str(r["prim_path"]) for r in records if "/egg_basket/" in str(r.get("prim_path"))}
            if len(baskets) != 1:
                raise ValueError("basket label ambiguous")
            self.paths["basket"] = baskets.pop()
            self.basket = _fixed_basket(stage, self.paths["basket"]).tolist()
        except Exception as exc:
            self.errors["basket"] = repr(exc)
        geometry = {}
        for label, path in self.paths.items():
            try:
                tris = visible_mesh(stage, path)
                vertices, ids = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
                self.surfaces[label] = (vertices, ids.reshape(-1, 3))
                digest = hashlib.sha256(tris.tobytes()).hexdigest()
                filename = f"visible-{digest}.npy"
                if not (self.root / filename).exists():
                    np.save(self.root / filename, tris, allow_pickle=False)
                rounded = np.round(tris, 7)
                rounded[rounded == 0] = 0.0  # Normalize signed zero after frame conversion.
                geometry[label] = {
                    "file": filename,
                    "triangle_sha256": digest,
                    "units": "mm",
                    "local_mesh_1e7mm_sha256": hashlib.sha256(rounded.tobytes()).hexdigest(),
                }
            except Exception as exc:
                self.errors[label + "_mesh"] = repr(exc)
        try:
            self.sockets = socket_contours(stage, self.paths["tray"])
        except Exception as exc:
            self.errors["apertures"] = repr(exc)
        self.tensor_views = {}
        self.tensor_filters = {}
        if device.startswith("cuda"):
            for egg in EGGS:
                try:
                    keys = (*FINGERS, "tray", "lid", "basket", *(name for name in EGGS if name != egg))
                    filters = [self.paths[key] for key in keys]
                    view = simulation.create_rigid_contact_view(
                        self.paths[egg], filters, max_contact_data_count=1024
                    )
                    if (view.sensor_count, view.filter_count) != (1, len(keys)):
                        raise ValueError("unexpected contact view shape")
                    self.tensor_views[egg] = view
                    self.tensor_filters[egg] = keys
                except Exception as exc:
                    self.errors[egg + "_tensor"] = repr(exc)
        meta = {
            "device": device,
            "tensor_filter_order": self.tensor_filters,
            "actors": self.paths,
            "visible_geometry": geometry,
            "missing": self.errors,
            "aperture_z_mm": self.sockets[0] if self.sockets else None,
            "apertures_mm": [list(poly.exterior.coords) for poly in self.sockets[1]] if self.sockets else [],
            "hinge_limits_rad": list(self.hinge[1:]) if self.hinge else None,
            "sampling_phase": "post_native_sim_step",
            "native_substep_onset_time": None,
        }
        from .egg_calibration import ceilings

        scope = {
            "physics_device": device,
            "native_device_ordinal": getattr(simulation, "device_ordinal", None),
            "robot": robot,
            "finger_and_shell_local_meshes_rounded_to_1e_minus7_mm": {
                k: v["local_mesh_1e7mm_sha256"] for k, v in geometry.items() if k in (*EGGS, *FINGERS)
            },
            "stage_profile_sha256": hashlib.sha256(
                Path(__file__).with_name("asset_patches.py").read_bytes()
            ).hexdigest(),
            "asset_table_sha256": hashlib.sha256(
                Path(__file__).with_name("asset_patches.json").read_bytes()
            ).hexdigest(),
            "sampling_phase": "post_native_sim_step",
            "impulse_unit": "N·s",
            "dt_s": 0.004,
        }
        limits, error = ceilings(receipt, scope)
        meta.update(
            calibration_scope=scope,
            noise_ceilings_Ns=limits,
            calibration_error=error,
            calibration_receipt=receipt,
        )
        (self.root / "metadata.json").write_text(json.dumps(meta))
        self.stream = gzip.open(self.root / "poses.jsonl.gz", "wt", compresslevel=1)
        self.pending = []

    def sample(self, step, phase, clock):
        positions, missing = {}, {}
        for view, links in self.views:
            try:
                rigid = next(iter(links.values())) is None
                transforms = array(view.get_transforms() if rigid else view.get_link_transforms())[0]
                for key, idx in links.items():
                    pose = transforms if rigid else transforms[idx]
                    if np.isfinite(pose).all() and abs(np.linalg.norm(pose[3:]) - 1) < 0.001:
                        positions[key] = pose.tolist()
            except Exception as exc:
                missing[",".join(links)] = repr(exc)
        if self.basket is not None:
            positions["basket"] = self.basket
        ratio = None
        if self.hinge:
            view, lo, hi = self.hinge
            try:
                value = float(array(view.get_dof_positions())[0, 0])
                ratio = (value - lo) / (hi - lo) if math.isfinite(value) else None
            except Exception as exc:
                missing["hinge"] = repr(exc)
        tensors = {}
        for egg, view in self.tensor_views.items():
            try:
                matrix = array(view.get_contact_force_matrix(0.004))[0]
                net = array(view.get_net_contact_forces(0.004))[0]
                if (
                    matrix.shape != (len(self.tensor_filters[egg]), 3)
                    or not np.isfinite(matrix).all()
                    or not np.isfinite(net).all()
                ):
                    raise ValueError("invalid tensor forces")
                tensors[egg] = {"normals_N": matrix.tolist(), "net_normal_N": net.tolist()}
            except Exception as exc:
                missing[egg + "_tensor"] = repr(exc)
        valid = clock() == step
        self.pending.append(
            {
                "step": step,
                "phase": phase,
                "source_step": step if valid else None,
                "poses": positions if valid else {},
                "lid_ratio": ratio if valid else None,
                "tensor_forces": tensors if valid else {},
                "missing": missing,
            }
        )
        if len(self.pending) >= 128:
            self.flush()

    def flush(self):
        if self.pending:
            self.stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in self.pending)
            self.pending.clear()
        self.stream.flush()

    def evaluate(self):
        self.flush()
        self.stream.close()
        return evaluate_archive(self.root)


def _pair_loads(report, names):
    loads = {egg: {} for egg in EGGS}
    for header in report["headers"]:
        actors = [names.get(header["paths"]["actor" + str(i)], "other") for i in (0, 1)]
        points = header["contacts"]
        for index, egg in enumerate(actors):
            if egg not in EGGS or not points:
                continue
            other = actors[1 - index]
            load = loads[egg].setdefault(other, [np.zeros(3), 0.0, None])
            vectors = np.asarray([point["impulse"] for point in points])
            if not np.isfinite(vectors).all():
                raise ValueError("nonfinite native impulse")
            load[0] += vectors.sum(axis=0) * (1 if index == 0 else -1)
            load[1] += float(np.linalg.norm(vectors, axis=1).sum())
            for point in points:
                sep = point.get("separation")
                if sep is not None and math.isfinite(sep):
                    load[2] = sep if load[2] is None else min(load[2], sep)
    return loads


def _new_egg():
    return {
        "lift_carry": None,
        "release": None,
        "withdrawal": None,
        "supported_stable": None,
        "stable": None,
        "socket_id": None,
        "force_geometry": {},
    }


def _observed_carry(state, starts, step, positions, loads, clearance, thresholds):
    from numpy.linalg import norm

    egg = np.asarray(positions["egg"][:3])
    for arm in range(2):
        left, right = FINGERS[2 * arm : 2 * arm + 2]
        if any(name not in positions or name not in thresholds for name in (left, right)):
            starts.pop(arm, None)
            continue
        a, b = (np.asarray(positions[name][:3]) for name in (left, right))
        mid, width = (a + b) * 0.5, float(norm(a - b))
        both = all(norm(loads.get(name, ([0, 0, 0],))[0]) > thresholds[name] for name in (left, right))
        if both and state["release"] is None:
            first = starts.get(arm)
            if first is None or first["last"] != step - 1:
                first = starts[arm] = {"step": step, "egg": egg, "mid": mid}
            first["last"] = step
            if (
                state["lift_carry"] is None
                and step - first["step"] >= 25
                and clearance is not None
                and clearance > 0
                and norm(egg - first["egg"]) >= 0.015
                and norm((egg - first["egg"]) - (mid - first["mid"])) <= 0.005
            ):
                state["lift_carry"] = {
                    "arm": arm,
                    "first_step": first["step"],
                    "step": step,
                    "minimum_clearance_m": clearance,
                }
            if state["lift_carry"] and state["lift_carry"]["arm"] == arm:
                state["gripping_span_m"] = width
        else:
            starts.pop(arm, None)
        carry = state["lift_carry"]
        if not carry or carry["arm"] != arm:
            continue
        unloaded = all(loads.get(name, (None, 0))[1] <= thresholds[name] for name in (left, right))
        distance = float(norm(mid - egg))
        if state["release"] is None and unloaded and width >= state["gripping_span_m"] + 0.002:
            state["release"] = {"step": step, "distance_m": distance, "jaw_span_m": width}
        if state["release"] and not state["withdrawal"] and distance >= state["release"]["distance_m"] + 0.015:
            state["withdrawal"] = {"step": step, "distance_gain_m": distance - state["release"]["distance_m"]}


def _surface_at(geom, poses, finger, egg):
    import hppfcl

    from .evaluator import _pair_penetration_mm

    def transform(name):
        pose = poses[name]
        return Rotation.from_quat(pose[3:]).as_matrix(), np.asarray(pose[:3]) * 1000

    fa, fb = transform(finger), transform(egg)
    a, b = geom[finger], geom[egg]
    oa = hppfcl.CollisionObject(a["bvh"], hppfcl.Transform3f(*fa))
    ob = hppfcl.CollisionObject(b["bvh"], hppfcl.Transform3f(*fb))
    gap = float(hppfcl.distance(oa, ob, hppfcl.DistanceRequest(), hppfcl.DistanceResult()))
    depth = float(_pair_penetration_mm(a, fa, b, fb))
    intersect = bool(depth > 0) if math.isfinite(depth) and depth > 0 else None
    if not math.isfinite(depth) and (a["convex"] is None or b["convex"] is None):
        # The BVH penetration helper returns NaN for a transverse triangle
        # crossing with no quantified interior witness.
        intersect = True
    if intersect is None and math.isfinite(gap) and gap > 0 and depth == 0:
        intersect = False
    return {
        "gap_mm": 0.0 if intersect else max(0.0, gap) if math.isfinite(gap) else None,
        "penetration_lower_bound_mm": depth if math.isfinite(depth) else None,
        "visible_intersection": intersect,
        "zero_witness_excludes_intersection": False,
    }


def evaluate_archive(root):
    from collections import deque
    from itertools import groupby

    from shapely.geometry import Polygon

    from .evaluator import _build_fcl_geom
    from .raw_contacts import iter_records

    root = Path(root)
    meta = json.loads((root / "metadata.json").read_text())
    thresholds = meta.get("noise_ceilings_Ns", {})
    surfaces, geometries = {}, {}
    for name, spec in meta["visible_geometry"].items():
        tris = np.load(root / spec["file"], allow_pickle=False)
        if hashlib.sha256(tris.tobytes()).hexdigest() != spec["triangle_sha256"]:
            raise ValueError("visible mesh digest differs: " + name)
        v, f = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
        surfaces[name] = v, f.reshape(-1, 3)
    holes = [Polygon(coords) for coords in meta["apertures_mm"]]

    @lru_cache(maxsize=512)
    def section_at(egg, egg_pose, base_pose):
        vertices, faces = surfaces[egg]
        inv = Rotation.from_quat(base_pose[3:]).inv()
        local = (inv * Rotation.from_quat(egg_pose[3:])).apply(vertices)
        local += inv.apply(np.subtract(egg_pose[:3], base_pose[:3])) * 1000
        return seat_at_plane(local, faces, meta["aperture_z_mm"], holes)

    @lru_cache(maxsize=64)
    def basket_rim_at(basket_pose):
        return (
            basket_pose[2]
            + np.max(surfaces["basket"][0] @ Rotation.from_quat(basket_pose[3:]).as_matrix()[2]) * 0.001
        )

    @lru_cache(maxsize=1024)
    def egg_low_at(egg_name, egg_quat):
        return np.min(surfaces[egg_name][0] @ Rotation.from_quat(egg_quat).as_matrix()[2])

    states = {egg: _new_egg() for egg in EGGS}
    starts = {egg: {} for egg in EGGS}
    names = {p: k for k, p in meta["actors"].items()}
    tail = deque(maxlen=REST)
    gpu_tail = deque(maxlen=REST)
    covered, total = 0, 0
    direct_records = (
        r
        for r in iter_records(root.parent / "private-native-contacts")
        if r["channel"] == "direct" and r.get("action_phase") == 1
    )
    def unique_native_reads():
        previous = None
        for clock, group in groupby(direct_records, lambda row: row["read_step"]):
            if previous is not None and clock < previous:
                raise ValueError("native report times are not monotonic")
            previous = clock
            first = next(group)
            if next(group, None) is not None:
                first = dict(first, available=False, missing_reason="duplicate_direct_read")
            yield first

    reports = unique_native_reads()
    report = next(reports, None)
    last, ratio = None, None
    with gzip.open(root / "poses.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["phase"] != 1:
                continue
            step = row["step"]
            if last is not None and step <= last:
                raise ValueError("post-step poses are duplicate or out of order")
            while report is not None and report["read_step"] < step:
                report = next(reports, None)
            valid = bool(
                report
                and report["read_step"] == step
                and report["source_step"] == step
                and report["available"]
                and row["source_step"] == step
            )
            pos = row["poses"]
            loads = _pair_loads(report, names) if valid else None
            covered += int(valid)
            total += 1
            last, ratio = step, row["lid_ratio"]
            tail.append((step, pos, loads))
            gpu_tail.append(row.get("tensor_forces", {}))
            if not valid:
                for active in starts.values():
                    active.clear()
                continue
            rim = None
            if "basket" in pos and "basket" in surfaces:
                rim = basket_rim_at(tuple(pos["basket"]))
            for egg, state in states.items():
                if egg not in pos:
                    starts[egg].clear()
                    continue
                clearance = None
                if rim is not None and egg in surfaces:
                    low = egg_low_at(egg, tuple(pos[egg][3:]))
                    clearance = float(pos[egg][2] + low * 0.001 - rim)
                _observed_carry(
                    state, starts[egg], step, dict(pos, egg=pos[egg]), loads[egg], clearance, thresholds
                )
                for finger in FINGERS:
                    if finger not in loads[egg]:
                        continue
                    vec, magnitude, separation = loads[egg][finger]
                    impulse = float(np.linalg.norm(vec))
                    if impulse <= thresholds.get(finger, 0):
                        continue
                    action_id = report.get("active_action") or report.get("action_id")
                    trace = state["force_geometry"].setdefault(str(action_id), {}).setdefault(finger, {})
                    if not trace or impulse > trace["peak"]["impulse_Ns"]:
                        event = {
                            "step": step,
                            "impulse_Ns": impulse,
                            "sum_point_magnitudes_Ns": magnitude,
                            "collision_separation_m": separation,
                            "poses": {k: pos[k] for k in (finger, egg) if k in pos},
                        }
                        trace.setdefault("first", event)
                        trace["peak"] = event
    if len(tail) == REST and tail[-1][0] - tail[0][0] == REST - 1:
        for egg, state in states.items():
            slots, support, xyz = [], [], []
            complete = geometry_complete = True
            other_load = False
            for step, pos, loads in tail:
                if egg not in pos or "tray" not in pos or egg not in surfaces or len(holes) != 4:
                    geometry_complete = False
                else:
                    slots.append(section_at(egg, tuple(pos[egg]), tuple(pos["tray"])))
                    xyz.append(pos[egg][:3])
                if loads is None or not {*FINGERS, "tray", "lid", "basket", *EGGS}.issubset(meta["actors"]):
                    complete = False
                else:
                    support.append(loads[egg].get("tray", ([0, 0, 0],))[0][2] > 0)
                    other_load |= any(
                        name != "tray" and val[1] > thresholds.get(name, 0) for name, val in loads[egg].items()
                    )
            tensor_frames = [frame[egg] for frame in gpu_tail if egg in frame]
            if tensor_frames and egg in meta.get("tensor_filter_order", {}):
                labels = meta["tensor_filter_order"][egg]
                tray_idx = labels.index("tray")
                matrices = np.array([frame["normals_N"] for frame in tensor_frames])
                nets = np.array([frame["net_normal_N"] for frame in tensor_frames])
                state["tensor_support"] = {
                    "unit": "N",
                    "channel": "separate PhysX filtered normal forces",
                    "sample_count": len(matrices),
                    "upward_tray_steps": int((matrices[:, tray_idx, 2] > 0).sum()),
                    "peak_unfiltered_residual_N": float(
                        np.linalg.norm(nets - matrices.sum(axis=1), axis=1).max()
                    ),
                    "nontray_filter_nonzero_steps": int(
                        (np.linalg.norm(np.delete(matrices, tray_idx, axis=1), axis=2) > 0).any(axis=1).sum()
                    ),
                }
            ids = {s["socket_id"] for s in slots}
            state["upward_support_steps"] = sum(map(int, support)) if complete else None
            state["rest_window"] = [tail[0][0], tail[-1][0]]
            if geometry_complete:
                span = np.ptp(np.asarray(xyz), axis=0)
                state["drift_upper_m"] = float(np.linalg.norm(span))
                if float(max(span)) > 0.002 or any(s["inside"] is False for s in slots):
                    state["supported_stable"] = state["stable"] = False
                elif len(ids) == 1 and None not in ids and all(s["inside"] is True for s in slots):
                    state["socket_id"] = next(iter(ids))
                    if (
                        complete
                        and set(FINGERS).issubset(thresholds)
                        and not other_load
                        and sum(support) >= 0.95 * REST
                        and np.linalg.norm(span) <= 0.002
                    ):
                        state["supported_stable"] = True
                        if state["withdrawal"] and state["withdrawal"]["step"] < tail[0][0]:
                            state["stable"] = True
    for egg, state in states.items():
        for action in state["force_geometry"].values():
            for finger, trace in action.items():
                for event in trace.values():
                    if "poses" not in event:
                        continue
                    poses = event.pop("poses")
                    try:
                        for name in (finger, egg):
                            if name not in geometries:
                                geometries[name] = _build_fcl_geom(*surfaces[name])
                        event.update(_surface_at(geometries, poses, finger, egg))
                    except Exception as exc:
                        event["geometry_missing"] = repr(exc)
                    event["noise_calibrated"] = finger in thresholds
    findings = []
    for egg, state in states.items():
        for action, actors in state["force_geometry"].items():
            for finger, trace in actors.items():
                for key, event in trace.items():
                    if (event.get("gap_mm") or 0) > 0 or event.get("visible_intersection") is True:
                        category = (
                            "visible_intersection"
                            if event.get("visible_intersection") is True
                            else "visible_gap"
                        )
                        level = "calibrated" if event["noise_calibrated"] else "uncalibrated"
                        findings.append(
                            f"{level}_{category}:{egg}:{finger}:{action}:{key}:step={event['step']}"
                        )
    used = [s["socket_id"] for s in states.values() if s["socket_id"] is not None]
    distinct = False if len(set(used)) != len(used) else True if len(used) == 4 else None
    lid = None if ratio is None else ratio >= 0.9
    result = {
        "task": "fill_egg_holder",
        "passed": conjunction([distinct, lid, *[s["stable"] for s in states.values()]]),
        "findings": findings,
        "eggs": states,
        "distinct_sockets": distinct,
        "lid_closed": lid,
        "lid_ratio": ratio,
        "final_step": last,
        "covered_action_steps": covered,
        "action_steps": total,
        "noise_ceilings_Ns": thresholds,
        "calibration_error": meta.get("calibration_error"),
        "support_ratio": None,
        "contact_evidence": "native source-step impulses; per-finger calibration is identified for each event",
        "substep_onset_time": None,
        "visible_contact_samples": "first and peak nonzero source step per action and named finger",
        "rest_steps": REST,
        "stability_limit_m": 0.002,
        "support_minimum_fraction": 0.95,
        "minimum_carry_steps": 25,
        "follow_distance_m": 0.015,
        "follow_tolerance_m": 0.005,
        "minimum_opening_gain_m": 0.002,
        "minimum_retreat_gain_m": 0.015,
    }
    (root / "audit.json").write_text(json.dumps(result, allow_nan=False))
    return result

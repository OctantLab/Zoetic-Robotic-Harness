"""M11 host-private placement and manipulation evidence. Lengths are metres and impulses are N·s."""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np

BLOCKS = ("block_0", "block_1", "block_2")
STACK_BLOCK_TASKS = ("stack_blocks", "stack_blocks_by_language", "stack_blocks_random")
PUSH_T_TASKS = ("push_T", "push_T_random")
TASK_OBJECTS: dict[str, tuple[str, ...]] = {
    "stack_blocks": BLOCKS,
    "stack_blocks_by_language": BLOCKS,
    "stack_blocks_random": BLOCKS,
    "deposit_coin": ("coin0", "piggy_bank"),
    "fill_egg_holder": ("target0", "target1", "target2", "target3", "egg_holder"),
    "push_T": ("t", "target_t"),
    "push_T_random": ("t", "target_t"),
}
MAX_TRACKED_TASK_OBJECTS = 16
DYNAMIC_PHYSICS_TYPES = frozenset({"rigid", "dynamic", "articulation"})
FINGER_LINKS = frozenset({"gripper_left", "gripper_right", "link7", "link8"})
HOLD = 125  # 0.5 seconds at 250 Hz, counted by consecutive post-action physics samples.
MIN_PUSH_WINDOW = 25  # 0.1 seconds (1 bucket at 250 Hz) minimum post-contact window when < HOLD samples remain.
ARMS = ("left", "right")


def conjunction(values):
    vals = list(values)
    return False if False in vals else (True if vals and all(v is True for v in vals) else None)


def is_dynamic_layout_record(rec: Mapping[str, Any], instance_types: Mapping[str, str] | None = None) -> bool:
    """Return True for movable rigid/dynamic bodies and non-robot scene articulations."""
    prim = str(rec.get("prim_path") or "")
    if prim.startswith("/World/envs/env_0/robot"):
        return False
    phys_type = str((rec.get("physics") or {}).get("type") or "").lower()
    if phys_type in DYNAMIC_PHYSICS_TYPES:
        return True
    inst = rec.get("inst_name")
    if inst and instance_types and str(instance_types.get(inst) or "").lower() in DYNAMIC_PHYSICS_TYPES:
        return True
    return False


def discover_task_actors(
    task: str,
    records: Mapping[str, Mapping[str, Any]],
    instance_types: Mapping[str, str] | None = None,
    *,
    max_objects: int = MAX_TRACKED_TASK_OBJECTS,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Discover up to `max_objects` tracked task actors prioritizing `TASK_OBJECTS[task]` first."""
    limit = max(1, int(max_objects))
    explicit = list(TASK_OBJECTS.get(task, ()))
    targets: list[str] = []
    seen: set[str] = set()
    for lbl in explicit:
        if lbl in records and not lbl.startswith("_") and lbl not in seen:
            targets.append(lbl)
            seen.add(lbl)
            if len(targets) >= limit:
                break
    if len(targets) < limit:
        for lbl, rec in records.items():
            if not isinstance(lbl, str) or not lbl or lbl.startswith("_") or lbl in seen:
                continue
            if is_dynamic_layout_record(rec, instance_types):
                targets.append(lbl)
                seen.add(lbl)
                if len(targets) >= limit:
                    break
    dynamic_targets = [
        lbl for lbl in targets
        if lbl in records and is_dynamic_layout_record(records[lbl], instance_types)
    ]
    paths = {lbl: str(records[lbl]["prim_path"]) for lbl in targets if records.get(lbl, {}).get("prim_path")}
    return targets, dynamic_targets, paths


def pair_fields(task: str, dynamic_targets: Sequence[str] = ()) -> list[tuple[str, str]]:
    """Return `(supporter, supported)` pairs; signed Z impulse acts on the second named object."""
    pairs: list[tuple[str, str]] = []
    if task in STACK_BLOCK_TASKS:
        pairs.extend([("table", b) for b in BLOCKS] + list(combinations(BLOCKS, 2)))
    elif task == "deposit_coin":
        pairs.append(("piggy_bank", "coin0"))
    elif task in PUSH_T_TASKS:
        pairs.append(("table", "t"))
    elif task == "sweep_blocks":
        cubes = [name for name in dynamic_targets if name.startswith("cube_")]
        for tool in ("broom", "broom_shovel"):
            if tool in dynamic_targets:
                pairs.extend((tool, cube) for cube in cubes)
        if "broom" in dynamic_targets and "broom_shovel" in dynamic_targets:
            pairs.append(("broom", "broom_shovel"))
    existing = {frozenset(p) for p in pairs}
    for obj in dynamic_targets:
        cand = ("table", obj)
        if frozenset(cand) not in existing:
            pairs.append(cand)
            existing.add(frozenset(cand))
    return pairs


class TaskContacts:
    """Keep task-scoped impulses, proxy distances, robot finger/arm contacts, and callback clocks."""

    def __init__(
        self,
        task: str,
        paths: Mapping[str, str],
        arm_paths: Mapping[str, str],
        *,
        targets: Sequence[str] | None = None,
        dynamic_targets: Sequence[str] | None = None,
    ) -> None:
        if targets is not None:
            self.targets = tuple(targets)
        elif task in TASK_OBJECTS:
            self.targets = tuple(TASK_OBJECTS[task])
        else:
            self.targets = tuple(paths.keys())[:MAX_TRACKED_TASK_OBJECTS]
        if dynamic_targets is not None:
            dyn = tuple(dynamic_targets)
        elif task in TASK_OBJECTS:
            dyn = ()
        else:
            dyn = self.targets
        self.paths = dict(paths)
        self.arm_paths = dict(arm_paths)
        self.pairs = pair_fields(task, dyn)
        # A sweep pushes horizontally; retain the world-frame XY impulse on the
        # second actor as well as the existing Z impulse and proxy separation.
        self.horizontal_pairs = self.pairs if task == "sweep_blocks" else ()
        self.hands = [(arm, name) for arm in ARMS for name in self.targets]
        self.arm_links = [(arm, name) for arm in ARMS for name in self.targets]
        self.columns = [
            "contact_delivery_step_min", "contact_delivery_step_max",
            "contact_source_step_min", "contact_source_step_max",
        ]
        for a, b in self.pairs:
            self.columns += [f"{a}:{b}:impulse_z_Ns", f"{a}:{b}:min_proxy_distance_m"]
        self.columns += [f"{a}:{b}:finger_impulse_Ns" for a, b in self.hands]
        self.columns += [f"{a}:{b}:arm_impulse_Ns" for a, b in self.arm_links]
        self.columns += [f"{name}:other_contact_Ns" for name in self.targets]
        for a, b in self.horizontal_pairs:
            self.columns.extend((f"{a}:{b}:impulse_x_Ns", f"{a}:{b}:impulse_y_Ns"))
        self.subscription = None
        self.error = None
        self._classify_cache: dict[str, tuple[str, str | None]] = {}
        self.reset()

    def reset(self):
        self.error = None
        self.observed = False
        self.impulses = dict.fromkeys(self.pairs, 0.0)
        self.horizontal = {pair: np.zeros(2) for pair in self.horizontal_pairs}
        self.gaps = dict.fromkeys(self.pairs, np.nan)
        self.finger = dict.fromkeys(self.hands, 0.0)
        self.arm_impulses = dict.fromkeys(self.arm_links, 0.0)
        self.other = dict.fromkeys(self.targets, 0.0)
        self.delivery = []
        self.source = []

    def _classify(self, path: str) -> tuple[str, str | None]:
        cached = self._classify_cache.get(path)
        if cached is not None:
            return cached
        res = self._classify_uncached(path)
        if len(self._classify_cache) < 8192:
            self._classify_cache[path] = res
        return res

    def _classify_uncached(self, path: str) -> tuple[str, str | None]:
        for name, root in self.paths.items():
            if path == root or path.startswith(root + "/"):
                return "target", name
        for arm, root in self.arm_paths.items():
            if path == root or path.startswith(root + "/"):
                leaf = path.rsplit("/", 1)[-1]
                if leaf in FINGER_LINKS:
                    return "finger", arm
                return "arm", arm
        if "/Table/" in path:
            return "table", "table"
        return "other", None

    def identify(self, path: str) -> str | None:
        kind, name = self._classify(path)
        if kind in ("target", "finger", "table"):
            return name
        return None

    def collect(self, h, data, actors, delivery_step, source_step=None):
        native = (data[i] for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data))
        return self.collect_points(((p.impulse, getattr(p, "separation", None)) for p in native),
                                   actors, delivery_step, source_step)

    def collect_points(self, points, actors, delivery_step, source_step=None, *, robot_peak=False):
        c0, c1 = self._classify(actors[0]), self._classify(actors[1])
        if c0[0] != "target" and c1[0] != "target":
            if robot_peak:
                peak = 0.
                for vec, _ in points:
                    magnitude = math.hypot(*vec)
                    if not math.isfinite(magnitude):
                        raise ValueError("non-finite contact impulse")
                    peak = max(peak, magnitude)
                return peak
            return 0.
        names = (
            c0[1] if c0[0] in ("target", "table") else None,
            c1[1] if c1[0] in ("target", "table") else None,
        )
        pair_imp = names if names in self.impulses else (names[::-1] if names[::-1] in self.impulses else None)
        sign = -1.0 if pair_imp == names else 1.0
        finger_pair = None
        arm_pair = None
        if pair_imp is None:
            if c0[0] == "finger" and c1[0] == "target":
                finger_pair = (c0[1], c1[1])
            elif c1[0] == "finger" and c0[0] == "target":
                finger_pair = (c1[1], c0[1])
            elif c0[0] == "arm" and c1[0] == "target":
                arm_pair = (c0[1], c1[1])
            elif c1[0] == "arm" and c0[0] == "target":
                arm_pair = (c1[1], c0[1])

        sum_x = sum_y = sum_z = magnitude = peak = 0.0
        has_points = False
        gap = math.inf
        horizontal = pair_imp in self.horizontal
        named_tool = horizontal and pair_imp[0] != "table"
        for vec, d in points:
            has_points = True
            x, y, z = vec
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError("non-finite contact impulse")
            if pair_imp is not None:
                sum_z += z
                if horizontal:
                    sum_x += x
                    sum_y += y
                if d is not None and math.isfinite(d):
                    gap = min(gap, d)
            if pair_imp is None or named_tool or robot_peak:
                norm = math.sqrt(x*x + y*y + z*z)
                magnitude += norm
                if robot_peak:
                    peak = max(peak, norm)
        if not has_points:
            return 0.
        if pair_imp is not None:
            self.impulses[pair_imp] += sign * sum_z
            if horizontal:
                self.horizontal[pair_imp][0] += sign * sum_x
                self.horizontal[pair_imp][1] += sign * sum_y
            if gap != math.inf:
                self.gaps[pair_imp] = min(float(gap), self.gaps[pair_imp])
            if named_tool:
                for name in pair_imp:
                    self.other[name] += magnitude
        elif finger_pair in self.finger:
            self.finger[finger_pair] += magnitude
        elif arm_pair in self.arm_impulses:
            self.arm_impulses[arm_pair] += magnitude
        else:
            for kind, name in (c0, c1):
                if kind == "target" and name in self.other:
                    self.other[name] += magnitude
        self.delivery.append(delivery_step)
        self.source.append(source_step)
        return peak

    def values(self):
        if self.subscription is None or self.error:
            return [np.nan] * len(self.columns)
        clocks = []
        for stamps in (self.delivery, self.source):
            clocks += [min(stamps), max(stamps)] if stamps and None not in stamps else [np.nan, np.nan]
        for pair in self.pairs:
            clocks += [self.impulses[pair], self.gaps[pair]]
        return (
            clocks
            + list(self.finger.values())
            + list(self.arm_impulses.values())
            + list(self.other.values())
            + [component for vector in self.horizontal.values() for component in vector]
        )


def startup_contact_fixture(task, seed, layout, robot, device):
    return (task, seed, layout, robot, device) == ("stack_blocks", 0, 21, "b601", "cpu")


def check_startup_contacts(rows, columns):
    """Known independently resting blocks in the 0/21 model-free acceptance fixture."""
    report = {"ok": False, "samples": 0, "per_block": {},
              "scope": "startup only; each block on the table, direct source and callback delivery"}
    if rows is None or not len(rows):
        return report
    idx = {name: i for i, name in enumerate(columns)}
    necessary = ["action_phase", "step_idx", "direct_buffer_available", "contact_source_step_min",
                 "contact_source_step_max", "callback_contact_delivery_step_min"]
    for name in BLOCKS:
        necessary += [f"table:{name}:impulse_z_Ns", f"callback_table:{name}:impulse_z_Ns"]
    if any(k not in idx for k in necessary):
        report["missing_columns"] = [k for k in necessary if k not in idx]
        return report
    startup = rows[rows[:, idx["action_phase"]] == 0]
    report["samples"] = len(startup)
    clock = startup[:, idx["step_idx"]]
    direct = ((startup[:, idx["direct_buffer_available"]] == 1)
              & (startup[:, idx["contact_source_step_min"]] == clock)
              & (startup[:, idx["contact_source_step_max"]] == clock))
    callback = np.isfinite(startup[:, idx["callback_contact_delivery_step_min"]])
    for name in BLOCKS:
        key = f"table:{name}:impulse_z_Ns"
        direct_load = direct & (startup[:, idx[key]] > 1e-9)
        callback_load = callback & (startup[:, idx["callback_" + key]] > 1e-9)
        report["per_block"][name] = {
            "direct_upward_source_samples": int(direct_load.sum()),
            "callback_upward_delivery_samples": int(callback_load.sum()),
            "direct_upward_impulse_Ns": float(startup[direct_load, idx[key]].sum(dtype=np.float64)),
        }
    report["ok"] = bool(len(startup) == 500 and np.all(np.diff(clock) == 1) and
                        all(v["direct_upward_source_samples"] and v["callback_upward_delivery_samples"]
                            for v in report["per_block"].values()))
    return report


def _release_trace(rows, idx, target, max_drift_mm):
    """Opening must follow a measured closed-hand contact on the same object."""
    result = dict(release=None, withdrawal=None, position_stable=None, target=target,
                  release_step=None, withdrawal_step=None, max_drift_mm=None, findings=[])
    keys = [f"{target}__{k}" for k in "xyz"]
    if len(rows) < 2 or not all(k in idx for k in [*keys, "left_gripper", "right_gripper", "step_idx"]):
        return result
    xyz = rows[:, [idx[k] for k in keys]]
    tick = rows[:, idx["step_idx"]]
    if not np.isfinite(tick).all() or not np.all(np.diff(tick) == 1):
        result["findings"].append("missing_consecutive_physics_steps")
        return result
    candidate = None
    for arm in ARMS:
        g = rows[:, idx[f"{arm}_gripper"]]
        touch_key = f"{arm}:{target}:finger_impulse_Ns"
        if touch_key not in idx:
            continue
        force = rows[:, idx[touch_key]]
        for j in np.flatnonzero((g[1:] >= 0.8) & (g[:-1] < 0.8)) + 1:
            # Allow the fingers to lose contact before reaching the open threshold.
            prev = slice(max(0, j - HOLD), j)
            held = np.flatnonzero((force[prev] > 1e-9) & (g[prev] < 0.8))
            if not len(held):
                continue
            held_idx = prev.start + int(held[-1])
            if np.min(g[held_idx : j + 1]) < g[held_idx] - 0.03:
                continue
            after = np.flatnonzero(force[j:] > 1e-9)
            lost = j + int(after[-1]) if len(after) else held_idx
            if lost >= j + 25 or lost + 1 >= len(rows) or not np.isfinite(force[held_idx:]).all():
                continue
            if candidate is None or j > candidate[0]:
                candidate = (j, arm, held_idx, lost)
    if candidate is None:
        result["findings"].append("no_observed_target_release")
        return result
    j, arm, held_idx, lost = candidate
    result.update(release=True, opening_threshold_step=int(tick[j]), last_loaded_finger_step=int(tick[lost]),
                  release_step=int(tick[lost + 1]), release_arm=arm,
                  release_clock="first physics sample after last observed finger load; see contact clock for source or delivery precision")
    # The observation window begins at the latest verified withdrawal, not an earlier open episode.
    tip_keys = [f"{arm}_tcp_{k}" for k in "xyz"]
    if not all(k in idx for k in tip_keys):
        return result
    tcp = rows[:, [idx[k] for k in tip_keys]]
    if not np.isfinite(tcp[j:]).all() or not np.isfinite(xyz[j:]).all():
        return result
    # Compare actual TCP displacement away from the released object's location.
    gap = np.linalg.norm(tcp - xyz, axis=1)
    away = (gap >= gap[held_idx] + 0.020) & (np.linalg.norm(tcp - tcp[held_idx], axis=1) >= 0.020)
    if not np.isfinite(gap[held_idx]):
        return result
    if not away[-1]:
        result["withdrawal"] = False
        return result
    start = max(j, lost + 1)
    if np.any(~away[start:]):
        start += int(np.flatnonzero(~away[start:])[-1]) + 1
    result.update(withdrawal=True, withdrawal_step=int(tick[start]), withdrawn_samples=int(len(rows) - start),
                  final_tcp_target_distance_m=float(gap[-1]))
    if len(rows) - start < HOLD:
        return result
    drift = float(np.linalg.norm(xyz[start:] - xyz[start], axis=1).max() * 1000)
    result.update(position_stable=drift < max_drift_mm, max_drift_mm=drift)
    if drift >= max_drift_mm:
        result["findings"].append(f"post_release_drift:{target}:{drift:.3f}mm")
    return result


def _push_t_evidence(task: str, rows: np.ndarray, idx: Mapping[str, int], detail: dict[str, Any], *, max_drift_mm: float = 2.0, max_rot_drift_deg: float = 1.0) -> dict[str, Any]:
    """Three-valued physical verifier for `push_T` / `push_T_random`."""
    detail["unassisted_final_window"] = None
    req_pose = [*(f"t__{k}" for k in "xyz"), *(f"target_t__{k}" for k in "xyz")]
    req_quat = [*(f"t__q{k}" for k in "wxyz"), *(f"target_t__q{k}" for k in "wxyz")]
    if not all(k in idx for k in req_pose) or "step_idx" not in idx:
        detail.update(passed=None, findings=[*detail["findings"], "task_pose_coverage_missing"])
        return detail

    tick = rows[:, idx["step_idx"]]
    if not np.isfinite(tick).all() or (len(tick) > 1 and not np.all(np.diff(tick) == 1)):
        detail["findings"].append("missing_consecutive_physics_steps")
        detail["passed"] = None
        return detail

    t_xyz = rows[:, [idx[f"t__{k}"] for k in "xyz"]]
    target_xyz = rows[:, [idx[f"target_t__{k}"] for k in "xyz"]]
    if not np.isfinite(t_xyz).all() or not np.isfinite(target_xyz).all():
        detail["findings"].append("nonfinite_push_t_positions")
        detail["passed"] = None
        return detail

    # 1. Terminal 2D pose alignment + flat table resting height check against `target_t`
    if all(k in idx for k in req_quat):
        t_q = rows[:, [idx[f"t__q{k}"] for k in "wxyz"]]
        ref_q = rows[:, [idx[f"target_t__q{k}"] for k in "wxyz"]]
        if np.isfinite(t_q).all() and np.isfinite(ref_q).all() and np.linalg.norm(t_q[-1]) > 1e-8 and np.linalg.norm(ref_q[-1]) > 1e-8:
            qt_end = t_q[-1] / np.linalg.norm(t_q[-1])
            qref_end = ref_q[-1] / np.linalg.norm(ref_q[-1])
            ang_err_deg = float(2.0 * np.arccos(np.clip(abs(float(np.dot(qt_end, qref_end))), 0.0, 1.0)) * 180.0 / np.pi)
            xy_err_m = float(np.linalg.norm(t_xyz[-1, :2] - target_xyz[-1, :2]))
            dz_m = float(t_xyz[-1, 2] - target_xyz[-1, 2])
            detail["push_t_alignment"] = {
                "xy_error_mm": round(xy_err_m * 1000.0, 4),
                "angle_error_deg": round(ang_err_deg, 4),
                "z_above_target_mm": round(dz_m * 1000.0, 4),
                "xy_threshold_mm": 7.0,
                "angle_threshold_deg": 7.0,
            }
            aligned = bool(xy_err_m < 0.007 and ang_err_deg < 7.0 and 0.002 <= dz_m <= 0.018)
            detail["task_geometry"] = aligned
            if not aligned:
                detail["findings"].append(
                    f"push_t_misaligned:xy={xy_err_m * 1000.0:.2f}mm,ang={ang_err_deg:.2f}deg,dz={dz_m * 1000.0:.2f}mm"
                )
        else:
            t_q = None
            detail["findings"].append("nonfinite_push_t_orientations")
    else:
        t_q = None
        detail["findings"].append("push_t_orientation_missing")

    # 2. Robot non-contact & gripper withdrawal in final window (HOLD=125 or available post-contact window >= 25)
    robot_cols = [f"{arm}:t:{kind}_impulse_Ns" for arm in ARMS for kind in ("finger", "arm")]
    unwanted_cols = [*robot_cols, "t:other_contact_Ns"]
    missing_contacts = [col for col in unwanted_cols if col not in idx]
    win: np.ndarray | None = None
    last_robot_touch: tuple[int, str] | None = None
    if not missing_contacts:
        unwanted_mat = rows[:, [idx[c] for c in unwanted_cols]]
        if np.isfinite(unwanted_mat).all():
            active_steps = np.flatnonzero(np.any(np.abs(unwanted_mat) > 1e-9, axis=1))
            for arm in ARMS:
                acols = [c for c in (f"{arm}:t:finger_impulse_Ns", f"{arm}:t:arm_impulse_Ns") if c in idx]
                if acols:
                    touched = np.flatnonzero(np.any(rows[:, [idx[c] for c in acols]] > 1e-9, axis=1))
                    if len(touched) and (last_robot_touch is None or int(touched[-1]) > last_robot_touch[0]):
                        last_robot_touch = (int(touched[-1]), arm)
            tail_guard = min(MIN_PUSH_WINDOW, len(rows))
            if len(active_steps) and int(active_steps[-1]) >= len(rows) - tail_guard:
                detail["release"] = False
                detail["unassisted_final_window"] = False
                detail["findings"].append("target_in_contact_in_final_window")
            else:
                free_start = 0 if not len(active_steps) else (int(active_steps[-1]) + 1)
                avail = len(rows) - free_start
                if avail >= HOLD:
                    win = rows[-HOLD:]
                elif avail >= MIN_PUSH_WINDOW:
                    win = rows[free_start:]
                if win is not None:
                    detail["release"] = True
                    detail["unassisted_final_window"] = True
                    detail["final_window_samples"] = int(len(win))
                    if last_robot_touch is not None:
                        detail["release_step"] = int(tick[last_robot_touch[0] + 1])
                        detail["release_arm"] = last_robot_touch[1]
                else:
                    detail["findings"].append("insufficient_post_contact_window")
        else:
            detail["findings"].append("nonfinite_contact_telemetry")
    else:
        detail["findings"].append("contact_columns_missing:" + ",".join(missing_contacts))
        detail["missing_contact_columns"] = missing_contacts

    # Gripper withdrawal check from TCP positions
    tcp_arms = {
        arm: rows[:, [idx[f"{arm}_tcp_{k}"] for k in "xyz"]]
        for arm in ARMS
        if all(f"{arm}_tcp_{k}" in idx for k in "xyz")
    }
    if len(tcp_arms) == len(ARMS) and all(np.isfinite(v).all() for v in tcp_arms.values()):
        min_end_dist = min(float(np.linalg.norm(v[-1] - t_xyz[-1])) for v in tcp_arms.values())
        detail["final_tcp_target_distance_m"] = min_end_dist
        if detail["release"] is False:
            detail["withdrawal"] = False
        elif detail["release"] is None:
            pass
        elif last_robot_touch is not None:
            touch_i, touch_arm = last_robot_touch
            tcp_a = tcp_arms[touch_arm]
            tcp_disp = float(np.linalg.norm(tcp_a[-1] - tcp_a[touch_i]))
            gap_touch = float(np.linalg.norm(tcp_a[touch_i] - t_xyz[touch_i]))
            gap_end = float(np.linalg.norm(tcp_a[-1] - t_xyz[-1]))
            withdrawn = bool((tcp_disp >= 0.020 and gap_end >= gap_touch + 0.015) or min_end_dist >= 0.080)
            detail["withdrawal"] = withdrawn
            if not withdrawn:
                detail["findings"].append("gripper_not_withdrawn_from_t")
        else:
            withdrawn = bool(min_end_dist >= 0.080)
            detail["withdrawal"] = withdrawn
            if not withdrawn:
                detail["findings"].append("gripper_too_close_to_t")

    # 3. Table upward support impulse on `t` across final window
    force_key = "table:t:impulse_z_Ns"
    gap_key = "table:t:min_proxy_distance_m"
    link = dict(objects=["table", "t"], passed=None, min_proxy_distance_m=None, positive_delivery_samples=None)
    if win is not None and gap_key in idx:
        ds = win[:, idx[gap_key]]
        if np.any(np.isfinite(ds)):
            link["min_proxy_distance_m"] = float(np.nanmin(ds))
    if win is not None and force_key in idx:
        f = win[:, idx[force_key]]
        if np.isfinite(f).all():
            n_buckets = max(1, len(win) // 25)
            trimmed = f[-(n_buckets * 25):]
            npos = (trimmed > 1e-9).reshape(n_buckets, 25).sum(axis=1)
            pos_total = int((f > 1e-9).sum())
            link.update(
                positive_delivery_samples=pos_total,
                per_100ms=npos.tolist(),
                net_vertical_impulse_Ns=float(f.sum()),
                passed=True if np.all(npos > 0) else None,
            )
            detail["support_ratio"] = float((f > 1e-9).mean())
    detail["support_links"] = [link]
    detail["support"] = link["passed"]

    # 4. Positional & rotational stillness in final window (`max_drift_mm <= 2.0`, `max_rot_drift_deg <= 1.0`)
    if win is not None and t_q is not None:
        win_start = len(rows) - len(win)
        xyz_w = t_xyz[win_start:]
        q_w = t_q[win_start:]
        q_n = q_w / np.linalg.norm(q_w, axis=1, keepdims=True)
        dots = np.clip(np.abs(q_n @ q_n[0]), 0.0, 1.0)
        drift_mm = float(np.linalg.norm(xyz_w - xyz_w[0], axis=1).max() * 1000.0)
        rot_drift_deg = float((2.0 * np.arccos(dots) * 180.0 / np.pi).max())
        still = bool(drift_mm <= max_drift_mm and rot_drift_deg <= max_rot_drift_deg)
        detail.update(position_stable=still, max_drift_mm=drift_mm, max_rot_drift_deg=rot_drift_deg)
        if not still:
            detail["findings"].append(f"post_action_drift:t:pos={drift_mm:.3f}mm,rot={rot_drift_deg:.3f}deg")

    keys = ("release", "withdrawal", "position_stable", "support", "task_geometry", "unassisted_final_window")
    detail["passed"] = conjunction(detail[k] for k in keys)
    return detail


def task_evidence(task, rows, columns, meshes, mesh_check, *, max_drift_mm=2., egg_evidence=None):
    detail = dict(task=task, release=None, withdrawal=None, position_stable=None, support=None,
                  task_geometry=None, support_ratio=None, findings=[], required_window_samples=HOLD)
    if task == "fill_egg_holder":
        if egg_evidence is None:
            detail.update(passed=None, findings=["egg_source_steps_and_visible_meshes_unavailable"])
            return detail
        try:
            return egg_evidence()
        except (AttributeError, OSError, EOFError, ValueError, ImportError, RuntimeError, KeyError) as exc:
            detail.update(passed=None, findings=["egg_evidence_unavailable: " + str(exc)])
            return detail
    if task not in TASK_OBJECTS:
        detail.update(passed=None, findings=["no_task_specific_physical_verifier"])
        return detail
    if rows is None or not columns or not len(rows) or "action_phase" not in columns:
        detail.update(passed=None, findings=["post_startup_physics_samples_unavailable"])
        return detail
    idx = {c: i for i, c in enumerate(columns)}
    rows = np.asarray(rows)
    rows = rows[rows[:, idx["action_phase"]] == 1]
    labels = TASK_OBJECTS[task]
    if not len(rows) or not all(label + "__z" in idx for label in labels):
        detail.update(passed=None, findings=["task_pose_coverage_missing"])
        return detail
    detail["action_sample_count"] = len(rows)
    detail["action_step_range"] = [int(rows[0, idx["step_idx"]]), int(rows[-1, idx["step_idx"]])]
    detail["contact_clock"] = ("post-single-step PhysX buffer when acquired, otherwise callback delivery; raw callback aggregates recorded separately"
                               if "direct_buffer_available" in idx else "callback delivery; per-event source unavailable unless recorded")
    for typ in ("delivery", "source"):
        key = "contact_" + typ + "_step_min"
        if key in idx:
            vals = rows[:, idx[key]]
            detail[typ + "_steps_with_clock"] = int(np.isfinite(vals).sum())

    if task in PUSH_T_TASKS:
        return _push_t_evidence(task, rows, idx, detail, max_drift_mm=float(max_drift_mm))

    ordered = sorted(labels, key=lambda name: rows[-1, idx[name + "__z"]])
    target = "coin0" if task == "deposit_coin" else ordered[-1]
    detail.update(_release_trace(rows, idx, target, max_drift_mm))
    tail = rows[-HOLD:]
    continuous = len(tail) == HOLD and np.all(np.diff(tail[:, idx["step_idx"]]) == 1)
    links = [("piggy_bank", "coin0")] if task == "deposit_coin" else list(zip(("table", *ordered[:-1]), ordered))
    known_pairs = pair_fields(task, dynamic_targets=("coin0",) if task == "deposit_coin" else ())
    detail["support_links"] = []
    for a, b in links:
        pair = (a, b) if (a, b) in known_pairs else (b, a)
        key = f"{pair[0]}:{pair[1]}:"
        gap_key = key + "min_proxy_distance_m"
        force_key = key + "impulse_z_Ns"
        link = dict(objects=[a, b], passed=None, min_proxy_distance_m=None, positive_delivery_samples=None)
        if gap_key in idx:
            ds = tail[:, idx[gap_key]]
            if np.any(np.isfinite(ds)):
                link["min_proxy_distance_m"] = float(np.nanmin(ds))
        if continuous and force_key in idx:
            f = tail[:, idx[force_key]] * (1 if pair == (a, b) else -1)
            if np.isfinite(f).all():
                npos = (f > 1e-9).reshape(-1, 25).sum(axis=1)
                link.update(positive_delivery_samples=int(npos.sum()), per_100ms=npos.tolist(),
                            net_vertical_impulse_Ns=float(f.sum()), passed=True if np.all(npos > 0) else None)
        detail["support_links"].append(link)
    support = detail["support_links"]
    detail["support"] = conjunction(l["passed"] for l in support)
    # A second hand or an unassigned object supporting the target invalidates independent placement.
    manipulated = BLOCKS if task in STACK_BLOCK_TASKS else ("coin0",)
    unwanted = [f"{name}:other_contact_Ns" for name in manipulated]
    unwanted += [f"{arm}:{name}:finger_impulse_Ns" for arm in ARMS for name in manipulated]
    unwanted += [f"{arm}:{name}:arm_impulse_Ns" for arm in ARMS for name in manipulated if f"{arm}:{name}:arm_impulse_Ns" in idx]
    expected = {frozenset(pair) for pair in links}
    for a, b in known_pairs:
        col = f"{a}:{b}:impulse_z_Ns"
        if frozenset((a, b)) not in expected and (task in STACK_BLOCK_TASKS or col in idx):
            unwanted.append(col)
    independent = None
    if continuous and all(k in idx for k in unwanted):
        loads = tail[:, [idx[k] for k in unwanted]]
        if np.isfinite(loads).all():
            independent = not bool(np.any(np.abs(loads) > 1e-9))
    detail["unassisted_final_window"] = independent
    # A load observation has its own denominator and clock.
    if all(l["positive_delivery_samples"] is not None for l in support):
        masks = []
        for a, b in links:
            pair = (a, b) if (a, b) in known_pairs else (b, a)
            masks.append(tail[:, idx[f"{pair[0]}:{pair[1]}:impulse_z_Ns"]] * (1 if pair == (a, b) else -1) > 1e-9)
        detail["support_ratio"] = float(np.logical_and.reduce(masks).mean())
    if task in STACK_BLOCK_TASKS:
        readouts = {tuple(r["objects"]): r["triangle_surface_distance_mm"] for r in mesh_check.get("pairs", [])}
        ds = [readouts.get(tuple(sorted(pair))) for pair in links[1:]]
        detail["block_surface_distances_mm"] = ds
        if all(d is not None for d in ds):
            geom_ok = all(d <= 2.0 for d in ds)
            if task == "stack_blocks_by_language" and tuple(ordered) != BLOCKS:
                geom_ok = False
                detail["findings"].append(f"language_stack_order_mismatch:{ordered}")
            detail["task_geometry"] = geom_ok
        if continuous:
            for name in labels:
                xyz = tail[:, [idx[name + "__" + a] for a in "xyz"]]
                if not np.isfinite(xyz).all():
                    detail["position_stable"] = conjunction([detail["position_stable"], None])
                elif np.linalg.norm(xyz - xyz[0], axis=1).max() * 1000 >= max_drift_mm:
                    detail["position_stable"] = False
    elif all(label in meshes for label in labels):
        from .coin_geometry import verify_coin
        try:
            detail["coin_geometry"] = verify_coin(rows, idx, meshes)
            detail["task_geometry"] = detail["coin_geometry"]["passed"]
        except (ValueError, KeyError, RuntimeError, ImportError) as exc:
            detail["findings"].append(f"coin_geometry_unavailable:{exc}")
    keys = ("release", "withdrawal", "position_stable", "support", "task_geometry", "unassisted_final_window")
    detail["passed"] = conjunction(detail[k] for k in keys)
    return detail

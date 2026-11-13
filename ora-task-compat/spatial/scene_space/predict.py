"""Prediction: what will a planned motion touch, where, and what is likely to happen.

Three layers (see the analysis note):
  (a) geometry  - sweep the hand (or the whole arm) along the plan through the scene space;
  (b) coarse physics - a qualitative guess (slide / topple / pinned / blocked) with a confidence;
  (c) this run's own record - `beliefs` (from ledger.PredictionLedger) adjusts (b).

All inputs are estimates, so all outputs are estimates.  NumPy + stdlib only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from .geometry import pose_to_T, rotation_angle, slerp_R
from .space import FREE, OCC, UNSEEN, SceneSpace


@dataclass
class MotionPlan:
    arm: str
    start_pose: np.ndarray                     # (7,) end-effector pose xyz + quat xyzw
    target_pose: np.ndarray                    # (7,)
    finger_q: Optional[np.ndarray] = None      # finger joints during the motion
    joint_path: Optional[np.ndarray] = None    # (K, n_arm_joints): if given, the whole arm is swept
    held_points_ee: Optional[np.ndarray] = None  # carried object, as points in the ee frame (moves with the hand)
    ignore_ids: tuple = ()                     # lumps that are the carried object itself
    label: str = ""


# friction is unknown: treat the coefficient as uniform on this range
MU_RANGE = (0.3, 0.8)


def reaction_guess(blob, direction, contact_point, table_z, beliefs=None):
    """Qualitative reaction of a blob to being touched at `contact_point` while the tool
    travels along `direction`.  Returns dict(kind, confidence, basis)."""
    d = np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    h = max(blob.height_m, 1e-3)
    hc = float(np.clip(contact_point[2] - table_z, 0.0, h))
    c, s = np.cos(blob.yaw_rad), np.sin(blob.yaw_rad)
    dxy = d[:2]
    horiz = float(np.linalg.norm(dxy))
    basis = []
    if blob.kind == "robot_mount":
        out = {"kind": "blocked", "confidence": 0.8, "basis": ["structure at the robot's own mount: treated as fixed"]}
    elif d[2] < -0.75:
        # coming down onto it: pinned against the table unless hit off-centre on a slender shape
        off = float(np.linalg.norm(np.asarray(contact_point[:2]) - blob.box_centre_xy))
        slender = h / max(blob.width_m, 1e-3)
        if slender > 1.5 and off > 0.3 * max(blob.width_m, 1e-3):
            out = {"kind": "topple_or_slip", "confidence": 0.4,
                   "basis": ["pressed from above, off-centre, on a shape %.1fx taller than wide" % slender]}
        else:
            out = {"kind": "pinned", "confidence": 0.6,
                   "basis": ["pressed from above against the table: expect the arm to stop or stall, object stays"]}
    elif horiz < 0.3:
        out = {"kind": "brush", "confidence": 0.3, "basis": ["tool moving up or away at contact"]}
    else:
        u = dxy / horiz
        # extent of the footprint box along the push direction
        along = abs(u @ np.array([c, s])) * blob.length_m + abs(u @ np.array([-s, c])) * blob.width_m
        along = max(along, 1e-3)
        # block pushed at height hc tips over its far edge when mu * hc > along / 2
        mu_tip = along / (2 * max(hc, 1e-3))
        p_tip = float(np.clip((MU_RANGE[1] - mu_tip) / (MU_RANGE[1] - MU_RANGE[0]), 0, 1))
        big = blob.footprint_m2 > 0.02 or blob.footprint_m2 * h > 1.5e-3
        basis.append("push height %.0f mm on a lump %.0f mm high, %.0f mm deep along the push; "
                     "tips if friction > %.2f (assumed range %.1f-%.1f)"
                     % (hc * 1e3, h * 1e3, along * 1e3, mu_tip, MU_RANGE[0], MU_RANGE[1]))
        if big:
            out = {"kind": "blocked_or_heavy_slide", "confidence": 0.35,
                   "basis": basis + ["large lump (footprint %.0f cm2): may be heavy or fixed; weight is not observable"
                                     % (blob.footprint_m2 * 1e4)]}
        elif p_tip > 0.65:
            out = {"kind": "topple", "confidence": round(0.35 + 0.4 * p_tip, 2), "basis": basis}
        elif p_tip < 0.3:
            out = {"kind": "slide", "confidence": round(0.35 + 0.4 * (1 - p_tip), 2), "basis": basis}
        else:
            out = {"kind": "slide_or_topple", "confidence": 0.4, "basis": basis}
    if blob.hidden_fraction > 0.5:
        out["confidence"] = round(out["confidence"] * 0.8, 2)
        out["basis"].append("more than half of its sides border unseen space: real extent may be larger")
    if beliefs is not None:
        out = beliefs.adjust(blob.id, out)
    out["confidence"] = round(float(out["confidence"]), 2)
    return out


def _lookup(space: SceneSpace, pts):
    """Blob id (0 none), state (-1 outside grid) for world points."""
    ijk, inside = space.voxel_index(pts)
    ids = np.zeros(len(pts), np.int32)
    state = np.full(len(pts), -1, np.int8)
    q = ijk[inside]
    ids[inside] = space.label[q[:, 0], q[:, 1], q[:, 2]]
    state[inside] = space.state[q[:, 0], q[:, 1], q[:, 2]]
    return ids, state


def predict_motion(space: SceneSpace, kin, plan: MotionPlan, beliefs=None, step_m=0.004, inflate_m=0.004,
                   table_margin_m=0.001, near_miss_m=0.02):
    """Sweep the plan through the scene space.

    Returns a dict with ordered `contacts` (first one = what is touched first), whether the
    table is touched, how much of the path runs through unseen space, and near misses.
    """
    k = kin[plan.arm]
    table_z = space.table["z"]
    T0, T1 = pose_to_T(plan.start_pose), pose_to_T(plan.target_pose)
    length = float(np.linalg.norm(T1[:3, 3] - T0[:3, 3]))
    ang = rotation_angle(T0[:3, :3], T1[:3, :3])
    if plan.joint_path is not None:
        n = len(plan.joint_path)
    else:
        n = int(max(2, np.ceil(length / step_m) + 1, np.ceil(ang / 0.02) + 1))
        tool, part, part_names = k.tool_points_in_ee(plan.finger_q)
        if plan.held_points_ee is not None and len(plan.held_points_ee):
            part_names = list(part_names) + ["held_object"]
            part = np.concatenate([part, np.full(len(plan.held_points_ee), len(part_names) - 1, np.int32)])
            tool = np.concatenate([tool, plan.held_points_ee])
    ignore = set(int(i) for i in plan.ignore_ids)
    gap_ids = set()
    if plan.joint_path is None:
        reg = k.pad_region(plan.finger_q)
        if reg is not None and reg["c_range"][1] - reg["c_range"][0] > space.cfg.voxel_m:
            # which lumps end up between the open finger pads at the target pose
            hv = space.cfg.voxel_m / 2
            A, B, C = np.meshgrid(np.arange(reg["c_range"][0] + hv / 2, reg["c_range"][1], hv),
                                  np.arange(reg["a_range"][0], reg["a_range"][1] + 1e-9, hv),
                                  np.arange(reg["t_range"][0], reg["t_range"][1] + 1e-9, hv), indexing="ij")
            loc = (A[..., None] * reg["c"] + B[..., None] * reg["a"] + C[..., None] * reg["t"]).reshape(-1, 3)
            gi, _ = _lookup(space, loc @ T1[:3, :3].T + T1[:3, 3])
            gap_ids = set(int(i) for i in np.unique(gi[gi > 0]))
    offs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * inflate_m
    contacts, seen_ids = [], {}
    table_hit = None
    unseen_steps, first_unseen = 0, None
    near = {}
    travel = (T1[:3, 3] - T0[:3, 3]) / (length or 1.0)
    prev_pts = None
    for i in range(n):
        s = i / (n - 1)
        if plan.joint_path is not None:
            pts, part, part_names = k.world_points(plan.joint_path[i], plan.finger_q)
            hand = pts.mean(0)
        else:
            R = slerp_R(T0[:3, :3], T1[:3, :3], s)
            t = T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * s
            pts = tool @ R.T + t
        if prev_pts is not None and len(prev_pts) == len(pts):
            vel = pts - prev_pts
        else:
            vel = np.tile(travel, (len(pts), 1))
        prev_pts = pts
        allp = (pts[:, None, :] + offs[None]).reshape(-1, 3)
        ids, state = _lookup(space, allp)
        ids = ids.reshape(len(pts), -1)
        state = state.reshape(len(pts), -1)
        if (state[:, 0] == UNSEEN).any():
            unseen_steps += 1
            if first_unseen is None:
                first_unseen = s
        low = pts[:, 2] < table_z + table_margin_m
        if low.any() and table_hit is None:
            j = int(np.argmin(pts[:, 2]))
            table_hit = {"target": "table", "at_fraction": round(s, 3), "at_distance_m": round(s * length, 4),
                         "point_m": [round(float(x), 4) for x in pts[j]], "tool_part": part_names[part[j]],
                         "at_start": i == 0, "depth_below_table_m": round(float(table_z - pts[j, 2]), 4),
                         "reaction": {"kind": "blocked", "confidence": 0.85,
                                      "basis": ["tool reaches the table plane: expect the arm to stop or stall"]}}
        touched = np.unique(ids[ids > 0])
        for bid in touched:
            bid = int(bid)
            if bid in seen_ids or bid in ignore:
                continue
            m = (ids == bid).any(1)
            cp = pts[m].mean(0)
            v = vel[m].mean(0)
            direction = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-9 else travel
            blob = space.blobs.get(bid)
            parts = sorted({part_names[p] for p in part[m]})
            rec = {"target": "blob", "id": bid, "blob_kind": blob.kind if blob else "?",
                   "at_fraction": round(s, 3), "at_distance_m": round(s * length, 4),
                   "point_m": [round(float(x), 4) for x in cp], "tool_part": parts,
                   "travel_direction": [round(float(x), 3) for x in direction],
                   "contact_height_above_table_m": round(float(cp[2] - table_z), 4),
                   "blob_height_m": round(float(blob.height_m), 4) if blob else None,
                   "blob_last_seen_seq": blob.last_seen_seq if blob else None,
                   "at_start": i == 0}
            # how far the tool would keep going after first touching: under ~1.5 voxels the
            # "contact" is within the reconstruction's resolution and may be a near miss
            rec["overlap_after_contact_m"] = round((1 - s) * length, 4)
            rec["margin_class"] = "graze" if (1 - s) * length < 1.5 * space.cfg.voxel_m else "solid"
            if blob is not None:
                if i == 0:
                    rec["reaction"] = {"kind": "already_touching", "confidence": 0.5,
                                       "basis": ["tool overlaps this lump before moving (held, resting on it, or a masking leak)"]}
                elif bid in gap_ids and "held_object" not in parts:
                    rec["reaction"] = {"kind": "enters_gripper_gap", "confidence": 0.5,
                                       "basis": ["the lump ends up between the open finger pads: a grasp approach; "
                                                 "it may be nudged, clearance is within the reconstruction's resolution"]}
                else:
                    rec["reaction"] = reaction_guess(blob, direction, cp, table_z, beliefs)
            seen_ids[bid] = rec
            contacts.append(rec)
        if i % 3 == 0:
            for bid, b in space.blobs.items():
                if bid in seen_ids or bid in ignore or b.voxels is None:
                    continue
                lo, hi = b.aabb_min - near_miss_m, b.aabb_max + near_miss_m
                inb = np.all((pts >= lo) & (pts <= hi), axis=1)
                if not inb.any():
                    continue
                bc = space.centres_of(b.voxels if len(b.voxels) <= 400 else b.voxels[:: len(b.voxels) // 400 + 1])
                d = np.sqrt(((pts[inb][:, None, :] - bc[None]) ** 2).sum(-1)).min()
                d = max(0.0, float(d) - space.cfg.voxel_m / 2)
                if d < near.get(bid, 1e9):
                    near[bid] = d
    first = next((c for c in contacts if not c["at_start"]), None)
    events = [c for c in contacts if not c["at_start"]]
    if table_hit and not table_hit["at_start"]:
        events.append(table_hit)
    events.sort(key=lambda c: c["at_fraction"])
    return {
        "schema": "scene_space.prediction.v1", "arm": plan.arm, "label": plan.label,
        "swept": "whole arm along joint path" if plan.joint_path is not None else "hand and fingers along a straight line",
        "path_length_m": round(length, 4), "rotation_rad": round(ang, 3), "steps": n,
        "scene_seq": space.seq,
        "contacts": contacts, "table": table_hit,
        "first_event": events[0] if events else None,
        "touching_at_start": [c["id"] for c in contacts if c["at_start"]],
        "carried_ids": sorted(ignore), "carried_points": 0 if plan.held_points_ee is None else int(len(plan.held_points_ee)),
        "between_fingers_at_target": sorted(gap_ids),
        "near_misses": [{"id": int(b), "clearance_m": round(d, 3)} for b, d in sorted(near.items(), key=lambda x: x[1])
                        if d <= near_miss_m and b not in seen_ids],
        "unseen": {"path_fraction": round(unseen_steps / n, 3),
                   "first_at_fraction": None if first_unseen is None else round(first_unseen, 3),
                   "meaning": "part of the swept volume has never been observed; contacts there cannot be predicted"},
        "claim_boundary": "geometric estimate from the reconstructed scene; does not certify clearance",
    }


def predict_close(space: SceneSpace, kin, arm, arm_state):
    """What is between the open fingers right now: will closing meet an object or nothing?"""
    k = kin[arm]
    out = {"schema": "scene_space.close_prediction.v1", "arm": arm, "scene_seq": space.seq}
    reg = k.pad_region(arm_state.finger_q)
    if reg is None:
        out.update(expect="unknown", confidence=0.0, basis=["finger pads not identified from the robot design"])
        return out
    lo, hi = reg["c_range"]
    out["gap_m"] = round(hi - lo, 4)
    if hi - lo < space.cfg.voxel_m:
        out.update(expect="unknown", confidence=0.0, basis=["fingers already nearly closed"])
        return out
    T = pose_to_T(arm_state.ee_pose_xyz_xyzw)
    v = space.cfg.voxel_m / 2
    g0 = np.arange(lo + v / 2, hi, v)
    g1 = np.arange(reg["a_range"][0], reg["a_range"][1] + 1e-9, v)
    g2 = np.arange(reg["t_range"][0], reg["t_range"][1] + 1e-9, v)
    A, B, C = np.meshgrid(g0, g1, g2, indexing="ij")
    local = A[..., None] * reg["c"] + B[..., None] * reg["a"] + C[..., None] * reg["t"]
    world = local.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]
    along = np.repeat(g0, len(g1) * len(g2))
    ids, state = _lookup(space, world)
    above = world[:, 2] > space.table["z"] + space.cfg.base_above_table_m
    inside = (state >= 0) & above
    found = {}
    for bid in np.unique(ids[ids > 0]):
        m = ids == bid
        n_vox = len(np.unique(space.flat(space.voxel_index(world[m])[0])))
        found[int(bid)] = {"id": int(bid), "voxels_in_gap": int(n_vox),
                           "width_along_jaw_m": round(float(along[m].max() - along[m].min() + space.cfg.voxel_m), 4)}
    unseen_frac = float((state[inside] == UNSEEN).mean()) if inside.any() else 1.0
    objs = [f for f in found.values() if f["voxels_in_gap"] >= 2 and space.blobs[f["id"]].kind == "object"]
    out["between_fingers"] = sorted(found.values(), key=lambda f: -f["voxels_in_gap"])
    out["unseen_fraction_of_gap"] = round(unseen_frac, 2)
    if objs:
        out.update(expect="meets_object", confidence=round(0.5 + 0.3 * min(1.0, objs[0]["voxels_in_gap"] / 8), 2),
                   basis=["%d voxel(s) of lump #%d lie between the finger pads" % (objs[0]["voxels_in_gap"], objs[0]["id"])])
    elif unseen_frac > 0.5:
        out.update(expect="unknown", confidence=0.2, basis=["most of the space between the fingers was never observed"])
    else:
        out.update(expect="closes_on_nothing", confidence=round(0.45 + 0.35 * (1 - unseen_frac), 2),
                   basis=["no reconstructed lump between the finger pads (thin objects under %.0f mm are not reconstructed)"
                          % ((space.cfg.voxel_m + space.cfg.base_above_table_m) * 1e3)])
    out["claim_boundary"] = "estimate of what is between the fingers; not a grasp prediction or proof"
    return out

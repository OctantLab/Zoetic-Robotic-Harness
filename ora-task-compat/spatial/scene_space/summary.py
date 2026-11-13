"""Short summary of the scene space for the model: small JSON plus a few plain lines.

Size is capped (default 3 kB of JSON).  Every number is an estimate and says so.
"""
from __future__ import annotations

import json

import numpy as np


def model_summary(space, changes=None, ledger=None, max_blobs=10, max_bytes=3000):
    tz = space.table["z"]
    objs = [b for b in space.blobs.values() if b.kind == "object"]
    mounts = [b for b in space.blobs.values() if b.kind == "robot_mount"]
    # relevance: on-table lumps first, bigger first; lumps that are just the robot's leak last
    objs.sort(key=lambda b: (b.near_robot and b.base_m > 0.02, -b.n_voxels))

    def one(b):
        d = {"id": b.id,
             "xy": [round(float(b.box_centre_xy[0]), 3), round(float(b.box_centre_xy[1]), 3)],
             "top_z": round(float(tz + b.height_m), 3),
             "lwh": [round(float(b.length_m), 3), round(float(b.width_m), 3), round(float(b.height_m), 3)],
             "yaw_deg": int(round(float(np.degrees(b.yaw_rad)))),
             "pm": round(float(b.pos_sigma_m), 3),
             "seen": "now" if b.last_seen_seq == space.seq else "seq %d" % b.last_seen_seq}
        if b.base_m > 0.02:
            d["off_table_by"] = round(float(b.base_m), 3)
        if b.hidden_fraction > 0.5:
            d["far_side_unseen"] = True
        if b.near_robot:
            d["touches_robot"] = True
        if b.moved_count:
            d["moved_times"] = b.moved_count
        return d

    out = {
        "schema": "scene_space.summary.v1",
        "note": "Estimates from this run's own cameras and robot readings (voxel %.0f mm). Not certified; "
                "lumps are unnamed. Objects lower than %.0f mm are not reconstructed."
                % (space.cfg.voxel_m * 1e3, (space.cfg.voxel_m + space.cfg.base_above_table_m) * 1e3),
        "frame": "world, metres; xy = footprint centre; lwh = footprint long side, short side, height above table; "
                 "pm = position uncertainty",
        "seq": space.seq,
        "table": {"z": round(tz, 4), "x": space.table["extent_xy_m"][0], "y": space.table["extent_xy_m"][1],
                  "from": "plane fit" if "plane fit" in space.table["source"] else "declared"},
        "never_observed_fraction": space.coverage()["unseen_fraction"],
        "lumps": [one(b) for b in objs[:max_blobs]],
        "lumps_not_listed": max(0, len(objs) - max_blobs),
        "robot_mount_lumps": len(mounts),
    }
    if changes:
        ch = [{k: c[k] for k in ("id", "change", "shift_xy_m", "height_change_m") if k in c}
              for c in changes if c["change"] not in ("unchanged", "not_observed") and c.get("kind") != "robot_mount"
              and not (c["change"] == "appeared" and c.get("near_robot"))]
        hidden = [c["id"] for c in changes if c["change"] == "not_observed" and c.get("kind") != "robot_mount"]
        out["since_last_snapshot"] = {"changed": ch, "could_not_be_reobserved": hidden}
    if ledger is not None and ledger.entries:
        s = ledger.stats()
        out["prediction_record_this_run"] = {
            "contact_predictions_checked": s["sample_sizes"]["precision_n"],
            "confirmed": sum(v for k, v in s["contact_outcomes"].items() if k.startswith("confirmed")),
            "no_visible_effect": s["contact_outcomes"].get("no_visible_effect", 0),
            "unpredicted_events": sum(s["unpredicted_events"].values())}
    while len(json.dumps(out, ensure_ascii=False)) > max_bytes and out["lumps"]:
        out["lumps"].pop()
        out["lumps_not_listed"] += 1
    return out


def summary_text(summary):
    lines = ["Scene space (estimates, seq %d): table z=%.3f m; %.0f%% of the volume never observed."
             % (summary["seq"], summary["table"]["z"], 100 * summary["never_observed_fraction"])]
    for b in summary["lumps"]:
        extra = []
        if b.get("off_table_by"):
            extra.append("off table by %.2f m" % b["off_table_by"])
        if b.get("far_side_unseen"):
            extra.append("far side unseen")
        if b.get("touches_robot"):
            extra.append("touching robot")
        if b.get("moved_times"):
            extra.append("moved %dx" % b["moved_times"])
        lines.append("  #%d at (%.3f, %.3f) +-%.3f, top z %.3f, about %.0fx%.0fx%.0f mm, seen %s%s"
                     % (b["id"], b["xy"][0], b["xy"][1], b["pm"], b["top_z"], b["lwh"][0] * 1e3, b["lwh"][1] * 1e3,
                        b["lwh"][2] * 1e3, b["seen"], ("; " + ", ".join(extra)) if extra else ""))
    ch = summary.get("since_last_snapshot")
    if ch:
        for c in ch["changed"]:
            lines.append("  change: #%s %s%s" % (c["id"], c["change"],
                                                 " by %.3f m" % c["shift_xy_m"] if "shift_xy_m" in c else ""))
        if ch["could_not_be_reobserved"]:
            lines.append("  not re-observed (hidden or out of view): " + ", ".join("#%d" % i for i in ch["could_not_be_reobserved"]))
    return "\n".join(lines)


def prediction_text(pred):
    """One or two plain lines for a motion prediction."""
    if pred is None:
        return "no prediction"
    ev = pred.get("first_event")
    parts = []
    if ev is None:
        parts.append("No contact predicted along the %.3f m path." % pred["path_length_m"])
    elif ev["target"] == "table":
        parts.append("Predicted to reach the table plane after %.3f m (%.0f%% of the path): arm likely stops."
                     % (ev["at_distance_m"], 100 * ev["at_fraction"]))
    else:
        r = ev.get("reaction") or {}
        parts.append("Predicted first contact: lump #%d after %.3f m (%.0f%% of the path), at %.0f mm above the table "
                     "(lump height %.0f mm), with %s; likely reaction: %s (confidence %.2f)."
                     % (ev["id"], ev["at_distance_m"], 100 * ev["at_fraction"], 1e3 * ev["contact_height_above_table_m"],
                        1e3 * (ev.get("blob_height_m") or 0), "/".join(ev["tool_part"]), r.get("kind"), r.get("confidence", 0)))
    if pred["near_misses"]:
        parts.append("Near misses: " + ", ".join("#%d (%.0f mm)" % (n["id"], n["clearance_m"] * 1e3) for n in pred["near_misses"][:4]) + ".")
    if pred["unseen"]["path_fraction"] > 0.05:
        parts.append("%.0f%% of the path passes through space never observed." % (100 * pred["unseen"]["path_fraction"]))
    return " ".join(parts)

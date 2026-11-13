"""HOST-ONLY offline evaluation against the simulator's internal state (仿真器内部状态).

This module is the only place in the prototype that opens a run's `private-*` files.  It is
a separate entry point on purpose:

  * it must never be imported by the scene space, the adapters, the replay or anything that
    could run inside the model's sandbox (tests/test_isolation.py checks this);
  * its output is for the host's offline report only.  Nothing it computes may be fed back
    to the scene space, to a tool, or to the model.

It compares a finished replay (timeline.jsonl, produced from public/ data only) with the
object poses the simulator logged per physics step (`private-physics.jsonl.gz`):

  A. reconstruction: is there a lump where each simulated object is, and how far is the
     lump's footprint centre from the object's origin (origin != geometric centre, so this is
     a loose bound);
  B. change detection: of the objects the simulator says moved during an action, how many
     did the change detector flag, and how many flagged changes had no moving object;
  C. prediction: of the objects that were disturbed (moved while not being carried), how many
     had a predicted contact beforehand.

Usage: python -B -m scene_space.host_eval.compare_sim_state --run <run dir> --replay <replay out dir>
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from collections import Counter

import numpy as np

MOVE_M, MOVE_RAD = 0.004, 0.07
REAL = ("moved", "toppled", "lifted", "vanished", "shrunk", "grew")


def _rot_angle(q0, q1):
    d = abs(float(np.dot(q0, q1)))
    return 2 * float(np.arccos(np.clip(d, -1, 1)))


def load_truth(run_dir):
    """action_id -> {first, last}: object poses and ee poses at the action's first / last logged step."""
    out, order = {}, []
    with gzip.open(os.path.join(run_dir, "private-physics.jsonl.gz"), "rt") as f:
        for line in f:
            x = json.loads(line)
            aid = x["action_id"]
            rec = {"objects": {b["label"]: (np.array(b["position_m"]), np.array(b["orientation_wxyz"])) for b in x["blocks"]},
                   "ee": {a: np.array(e["pose_xyz_xyzw"][:3]) for a, e in x["robot"]["end_effectors"].items()}}
            if aid not in out:
                out[aid] = {"first": rec, "last": rec}
                order.append(aid)
            else:
                out[aid]["last"] = rec
    return out, order


def _match(pos, lumps, pad=0.015):
    """Lump whose box (padded) contains the object's origin; nearest footprint centre wins."""
    best = None
    for l in lumps:
        if l["kind"] != "object":
            continue
        lo, hi = np.array(l["min"]) - pad, np.array(l["max"]) + pad
        if np.all(pos >= lo) and np.all(pos <= hi):
            d = float(np.linalg.norm(pos[:2] - np.array(l["xy"])))
            if best is None or d < best[0]:
                best = (d, l["id"])
    return best


def evaluate(run_dir, replay_dir):
    truth, order = load_truth(run_dir)
    rows = [json.loads(l) for l in open(os.path.join(replay_dir, "timeline.jsonl"))]
    recon, change, pred = [], Counter(), Counter()
    detail = []
    # A: first snapshot against the first logged state
    if order and rows:
        for label, (pos, _) in truth[order[0]]["first"]["objects"].items():
            m = _match(pos, rows[0]["lumps"])
            recon.append({"object": label, "lump": None if m is None else m[1],
                          "origin_to_footprint_centre_m": None if m is None else round(m[0], 4)})
    prev_lumps = rows[0]["lumps"] if rows else []
    carried_before = {}
    for r in rows[1:]:
        a = r["action"]
        if a and a["id"] in truth:
            t = truth[a["id"]]
            real_ids = {c["id"] for c in r["changes"] if c["change"] in REAL and c.get("kind") != "robot_mount"}
            appeared = {c["id"] for c in r["changes"] if c["change"] == "appeared"}
            preds = r.get("predictions") or {}
            contact_ids = {c["id"] for p in preds.values() for c in p["contacts"] if not c["at_start"]}
            carried_ids = {i for p in preds.values() for i in p.get("carried_ids", []) + p.get("touching_at_start", [])}
            for ids in carried_before.values():
                carried_ids |= set(ids)
            ee_d = {arm: t["last"]["ee"][arm] - t["first"]["ee"][arm] for arm in t["first"]["ee"]}
            moved_labels = set()
            for label, (p0, q0) in t["first"]["objects"].items():
                p1, q1 = t["last"]["objects"][label]
                d = p1 - p0
                if np.linalg.norm(d) < MOVE_M and _rot_angle(q0, q1) < MOVE_RAD:
                    continue
                moved_labels.add(label)
                m0, m1 = _match(p0, prev_lumps), _match(p1, r["lumps"])
                ids = {m[1] for m in (m0, m1) if m}
                # carried in the simulator's terms: stays within 12 cm of a hand and moves with it
                with_hand = any(np.linalg.norm(p0 - t["first"]["ee"][arm]) < 0.12 and np.linalg.norm(d - ee_d[arm]) < 0.03
                                for arm in ee_d)
                detected = bool(ids & (real_ids | appeared))
                change["truth_moved"] += 1
                change["truth_moved_detected" if detected else
                       "truth_moved_no_lump" if not ids else "truth_moved_not_flagged"] += 1
                if with_hand:
                    pred["carried_with_hand"] += 1
                    pred["carried_recognised" if ids & carried_ids else "carried_not_recognised"] += 1
                elif preds:
                    pred["disturbed"] += 1
                    ok = bool(ids & contact_ids) or bool(ids & carried_ids)
                    pred["disturbed_predicted_contact" if ids & contact_ids else
                         "disturbed_explained_as_carried" if ids & carried_ids else "disturbed_not_predicted"] += 1
                else:
                    pred["disturbed_during_action_without_plan"] += 1
                detail.append({"step": r["step"], "tool": a["tool"], "object": label,
                               "moved_m": round(float(np.linalg.norm(d)), 4), "with_hand": with_hand,
                               "lumps": sorted(ids), "detected": detected,
                               "predicted_contact": bool(ids & contact_ids), "carried_known": bool(ids & carried_ids)})
            # flagged changes with no moving object underneath
            for i in real_ids:
                l = next((x for x in prev_lumps + r["lumps"] if x["id"] == i), None)
                if l is None:
                    continue
                lo, hi = np.array(l["min"]) - 0.02, np.array(l["max"]) + 0.02
                hit = any(np.all(t[k]["objects"][lab][0] >= lo) and np.all(t[k]["objects"][lab][0] <= hi)
                          for lab in moved_labels for k in ("first", "last"))
                change["flagged"] += 1
                change["flagged_with_moving_object" if hit else "flagged_without_moving_object"] += 1
            # predicted contacts on lumps whose object did not move
            for i in contact_ids:
                l = next((x for x in prev_lumps if x["id"] == i), None)
                if l is None or l["kind"] != "object":
                    continue
                lo, hi = np.array(l["min"]) - 0.02, np.array(l["max"]) + 0.02
                if a["status"] in ("plan_rejected", "planner_failed"):
                    continue
                hit = any(np.all(t["first"]["objects"][lab][0] >= lo) and np.all(t["first"]["objects"][lab][0] <= hi)
                          for lab in moved_labels)
                pred["predicted_contacts"] += 1
                pred["predicted_contact_object_moved" if hit else "predicted_contact_object_still"] += 1
        carried_before = r.get("carried") or {}
        prev_lumps = r["lumps"]
    found = [x for x in recon if x["lump"] is not None]
    report = {
        "schema": "scene_space.host_eval.v1",
        "WARNING": "host-only: computed from the simulator's internal state; must not be shown to the model or fed to any tool",
        "run": run_dir, "replay": replay_dir,
        "reconstruction_first_snapshot": {
            "objects": len(recon), "with_a_lump": len(found),
            "median_origin_to_centre_m": round(float(np.median([x["origin_to_footprint_centre_m"] for x in found])), 4) if found else None,
            "per_object": recon,
            "caveat": "object origin is not its geometric centre, and touching objects merge into one lump"},
        "change_detection": dict(change),
        "prediction": dict(pred),
        "thresholds": {"moved_m": MOVE_M, "moved_rad": MOVE_RAD},
        "detail": detail,
    }
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="task run directory (host side; contains private-physics.jsonl.gz)")
    ap.add_argument("--replay", required=True, help="output directory of scene_space.replay for the same run")
    ap.add_argument("--out", help="where to write the report (default: <replay>/host-eval-PRIVATE.json)")
    a = ap.parse_args(argv)
    rep = evaluate(a.run, a.replay)
    out = a.out or os.path.join(a.replay, "host-eval-PRIVATE.json")
    with open(out, "w") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: rep[k] for k in ("reconstruction_first_snapshot", "change_detection", "prediction") }, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    main()

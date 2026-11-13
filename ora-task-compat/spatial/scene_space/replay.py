"""Offline replay: feed one recorded task run through the scene space, step by step.

For every recorded step, in the order things happened:
  1. BEFORE the step's snapshot is fused, predict what the step's action will touch, using
     only the scene as it was known at that moment (the commanded target comes from the
     model's own tool call);
  2. fuse the snapshot taken after the action;
  3. detect what changed;
  4. reconcile the prediction with the change and the action's public outcome.

Nothing here costs model quota and nothing reads simulator-internal state: the sim adapter
only opens the run's public/ directory.

Usage:
  python -B -m scene_space.replay --public <run>/public --out <dir> [--limit N] [--images every|key|none]
  python -B -m scene_space.replay --recorded <folder> --out <dir>        (real-robot recording layout)
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .render import top_view
from .session import TaskSpaceSession
from .space import SpaceConfig
from .summary import model_summary, summary_text


def replay(adapter, out_dir, limit=None, images="key", config=None, kin=None, quiet=False):
    os.makedirs(out_dir, exist_ok=True)
    steps_dir = os.path.join(out_dir, "steps")
    os.makedirs(steps_dir, exist_ok=True)
    kin = kin or adapter.kinematics(cache_dir=os.path.join(out_dir, "cache"))
    sess = TaskSpaceSession(kin, config or SpaceConfig())
    space, ledger = sess.space, sess.ledger
    timeline = []
    t_start = time.perf_counter()
    for step, ev in enumerate(adapter.events(limit=limit)):
        a = ev.action
        t0 = time.perf_counter()
        pend = sess.begin_action(a) if a is not None else None
        t_pred = time.perf_counter() - t0
        res = sess.end_action(a, ev.snapshot) if a is not None else sess.observe(ev.snapshot)
        changes, rec = res["changes"], res["timing"]
        preds = res.get("predictions") or {}
        entries = res.get("ledger") or []
        summ = sess.summary()
        row = {"step": step, "seq": ev.snapshot.seq, "snapshot": ev.snapshot.snapshot_id, "round": ev.round_index,
               "stamp_s": ev.snapshot.stamp_s,
               "action": None if a is None else {"id": a.action_id, "kind": a.kind, "tool": a.tool_name, "arms": a.arms,
                                                 "status": a.status, "failure_code": a.failure_code,
                                                 "stalled": a.stalled, "gripper_outcome": a.gripper_outcome},
               "prediction_text": {arm: p.get("text") for arm, p in preds.items()} or None,
               "predictions": preds or None, "close_predictions": res.get("close_predictions") or None,
               "changes": [c for c in changes if c["change"] != "unchanged"],
               "ledger": entries, "carried": {arm: sorted(h["ids"]) for arm, h in sess.held.items()},
               "timing": dict(rec, predict_s=round(t_pred, 4)),
               "n_lumps": len(space.blobs), "coverage": space.coverage(),
               "lumps": [{"id": b.id, "kind": b.kind, "xy": [round(float(x), 4) for x in b.box_centre_xy],
                          "c": [round(float(x), 4) for x in b.centroid],
                          "lwh": [round(float(b.length_m), 4), round(float(b.width_m), 4), round(float(b.height_m), 4)],
                          "min": [round(float(x), 4) for x in b.aabb_min], "max": [round(float(x), 4) for x in b.aabb_max],
                          "seen": b.last_seen_seq, "near_robot": b.near_robot} for b in space.blobs.values()],
               "summary_bytes": len(json.dumps(summ, ensure_ascii=False))}
        timeline.append(row)
        verdicts = [e.get("verdict") for e in entries]
        key = step == 0 or any(v in ("hit", "miss", "false_alarm", "disagree") for v in verdicts) \
            or any(c["change"] in ("moved", "toppled", "lifted", "vanished") and c.get("kind") != "robot_mount" for c in changes)
        if images == "every" or (images == "key" and key):
            arm0 = next(iter(preds), None)
            sess.render(os.path.join(steps_dir, "step-%04d-top.png" % step),
                        plan=(res.get("plans") or {}).get(arm0), prediction=preds.get(arm0))
        with open(os.path.join(steps_dir, "step-%04d-summary.json" % step), "w") as f:
            json.dump(summ, f, ensure_ascii=False)
        if not quiet:
            act = "-" if a is None else "%s/%s/%s" % (a.tool_name, a.status, a.failure_code or "")
            print("step %3d seq %3d  %-44s lumps %2d  %.2fs  %s" % (
                step, ev.snapshot.seq, act[:44], len(space.blobs), rec["total_s"], ",".join(v or "" for v in verdicts)))
    static_checks = sess.static
    wall = time.perf_counter() - t_start
    space.save(os.path.join(out_dir, "scene.json"), os.path.join(out_dir, "scene-voxels.npz"))
    top_view(space, os.path.join(out_dir, "scene-top.png"))
    ledger.save(os.path.join(out_dir, "prediction-ledger.jsonl"))
    with open(os.path.join(out_dir, "timeline.jsonl"), "w") as f:
        for row in timeline:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    final_summary = model_summary(space, None, ledger)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(final_summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary_text(final_summary) + "\n")
    tim = [r["timing"] for r in timeline]
    report = {
        "schema": "scene_space.replay_report.v1",
        "source": getattr(adapter, "public", None) or getattr(adapter, "root", None),
        "information_used": "only what the model's sandbox can read (public/ of the run, or the recorded folder)",
        "steps": len(timeline), "actions": sum(1 for r in timeline if r["action"]),
        "timing": {"first_snapshot_s": tim[0]["total_s"] if tim else None,
                   "later_snapshot_median_s": round(float(np.median([t["total_s"] for t in tim[1:]])), 3) if len(tim) > 1 else None,
                   "later_snapshot_max_s": round(float(np.max([t["total_s"] for t in tim[1:]])), 3) if len(tim) > 1 else None,
                   "prediction_median_s": round(float(np.median([t["predict_s"] for t in tim if t["predict_s"] > 0] or [0])), 3),
                   "replay_wall_s": round(wall, 1)},
        "static_check": dict(static_checks, meaning="snapshots with no action in between: any reported change is a false alarm of the change detector"),
        "prediction_stats": ledger.stats(),
        "final": {"lumps": len(space.blobs), "coverage": space.coverage(), "table": space.table,
                  "summary_bytes": len(json.dumps(final_summary, ensure_ascii=False))},
        "arm_base_estimates": {a: {"source": k.base_source, "residual_m": k.base_residual_m,
                                   "xyz": [round(float(x), 4) for x in k.T_world_base[:3, 3]]} for a, k in kin.items()},
    }
    with open(os.path.join(out_dir, "replay-report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    return report, space, ledger, timeline


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--public", help="a task run's public/ directory (simulation adapter)")
    src.add_argument("--recorded", help="a recorded-data folder (real-robot adapter layout)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--images", choices=("every", "key", "none"), default="key")
    ap.add_argument("--voxel", type=float, default=0.008)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--noise-sigma", type=float, default=0.0, help="add depth noise: sigma at 1 m, metres (robustness probe)")
    ap.add_argument("--noise-dropout", type=float, default=0.0, help="fraction of depth pixels dropped")
    ap.add_argument("--pose-error", type=float, default=0.0, help="fixed camera position error per camera, metres")
    args = ap.parse_args(argv)
    if args.public:
        from .adapters.harness_public import HarnessPublicRun
        adapter = HarnessPublicRun(args.public)
    else:
        from .adapters.recorded_folder import RecordedFolder
        adapter = RecordedFolder(args.recorded)
    if args.noise_sigma or args.noise_dropout or args.pose_error:
        from .adapters.noise import NoisyAdapter
        adapter = NoisyAdapter(adapter, args.noise_sigma, args.noise_dropout, args.pose_error)
    report, *_ = replay(adapter, args.out, limit=args.limit, images=args.images,
                        config=SpaceConfig(voxel_m=args.voxel), quiet=args.quiet)
    print(json.dumps({k: report[k] for k in ("steps", "actions", "timing", "static_check", "prediction_stats")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

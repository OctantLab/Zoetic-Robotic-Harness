"""HOST-ONLY: choose finished sensor-only (仅传感器模式) task runs for a batch replay.

Reads each run's config.json and launch-status.json (host files, not visible to the model)
only to decide which runs qualify; writes a JSON list for scene_space.batch.

Usage: python -B -m scene_space.host_eval.select_runs --generic <.../ora-task-compat/generic> --out runs.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os


def select_runs(generic, tasks=None, pattern="formal-", min_actions=5, skip_tasks=("fold_clothes",)):
    out = []
    for cfg in sorted(glob.glob(os.path.join(generic, "*", pattern + "*", "config.json"))):
        run = os.path.dirname(cfg)
        task = os.path.basename(os.path.dirname(run))
        if (tasks and task not in tasks) or task in skip_tasks:
            continue
        try:
            c = json.load(open(cfg))
        except Exception:
            continue
        if c.get("privileged_scene_info") or c.get("scene_truth_todos") or c.get("depth_camera") is False:
            continue
        if c.get("robot") not in (None, "b601"):
            continue
        status = {}
        if os.path.exists(os.path.join(run, "launch-status.json")):
            try:
                status = json.load(open(os.path.join(run, "launch-status.json")))
            except Exception:
                pass
        if (status.get("status") or status.get("state")) == "running":
            continue
        pub = os.path.join(run, "public")
        packets = glob.glob(os.path.join(pub, "observations", "obs-*", "packet.json"))
        depth = glob.glob(os.path.join(pub, "observations", "obs-*", "head", "depth.npz"))
        if len(packets) < min_actions + 1 or len(depth) < len(packets):
            continue
        if not os.path.exists(os.path.join(pub, "robot", "design", "robot.urdf")):
            continue
        out.append({"run": run, "task": task, "name": os.path.basename(run), "layout": c.get("layout_id"),
                    "harness": c.get("harness_release"), "model": c.get("policy_model"), "packets": len(packets)})
    return out



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generic", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", nargs="*")
    ap.add_argument("--pattern", default="formal-")
    ap.add_argument("--min-actions", type=int, default=5)
    a = ap.parse_args(argv)
    jobs = select_runs(a.generic, a.task, a.pattern, a.min_actions)
    with open(a.out, "w") as f:
        json.dump(jobs, f, ensure_ascii=False, indent=1)
    print(len(jobs), "runs ->", a.out)


if __name__ == "__main__":
    main()

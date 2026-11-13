"""HOST-ONLY: run compare_sim_state over every replay of a batch and add the numbers up.

Uses the simulator's internal state (仿真器内部状态).  Output is for the host's offline
report only and is written under <batch>/host-eval-PRIVATE/.

Usage: python -B -m scene_space.host_eval.batch_eval --batch <batch out dir>
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import numpy as np

from .compare_sim_state import evaluate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batch", required=True)
    a = ap.parse_args(argv)
    with open(os.path.join(a.batch, "batch-results.json")) as f:
        results = json.load(f)
    out_dir = os.path.join(a.batch, "host-eval-PRIVATE")
    os.makedirs(out_dir, exist_ok=True)
    tot = {"change": Counter(), "pred": Counter()}
    per_task = {}
    recon_objects = recon_found = 0
    offsets, skipped = [], []
    for r in results:
        if not r.get("ok"):
            continue
        if not os.path.exists(os.path.join(r["run"], "private-physics.jsonl.gz")):
            skipped.append(r["task"] + "/" + r["name"])
            continue
        try:
            rep = evaluate(r["run"], r["out"])
        except Exception as e:
            skipped.append("%s/%s: %s" % (r["task"], r["name"], e))
            continue
        with open(os.path.join(out_dir, "%s-%s.json" % (r["task"], r["name"])), "w") as f:
            json.dump(rep, f, ensure_ascii=False)
        rc = rep["reconstruction_first_snapshot"]
        recon_objects += rc["objects"]
        recon_found += rc["with_a_lump"]
        offsets += [o["origin_to_footprint_centre_m"] for o in rc["per_object"] if o["lump"] is not None]
        t = per_task.setdefault(r["task"], {"change": Counter(), "pred": Counter(), "runs": 0, "objects": 0, "found": 0})
        t["runs"] += 1
        t["objects"] += rc["objects"]
        t["found"] += rc["with_a_lump"]
        for k in ("change", "pred"):
            src = rep["change_detection" if k == "change" else "prediction"]
            tot[k].update(src)
            t[k].update(src)
    c, p = tot["change"], tot["pred"]
    summary = {
        "WARNING": "host-only: computed from the simulator's internal state; not for the model or any tool",
        "runs_evaluated": sum(t["runs"] for t in per_task.values()), "runs_skipped": skipped,
        "reconstruction_first_snapshot": {
            "objects": recon_objects, "with_a_lump": recon_found,
            "share": round(recon_found / recon_objects, 3) if recon_objects else None,
            "origin_to_centre_m": {"median": round(float(np.median(offsets)), 4), "p90": round(float(np.percentile(offsets, 90)), 4)} if offsets else None},
        "change_detection": dict(c, recall=round(c["truth_moved_detected"] / c["truth_moved"], 3) if c["truth_moved"] else None,
                                 flagged_backed_by_motion=round(c["flagged_with_moving_object"] / c["flagged"], 3) if c["flagged"] else None),
        "prediction": dict(p,
                           disturbed_predicted_share=round(p["disturbed_predicted_contact"] / p["disturbed"], 3) if p["disturbed"] else None,
                           predicted_contact_object_moved_share=round(p["predicted_contact_object_moved"] / p["predicted_contacts"], 3) if p["predicted_contacts"] else None,
                           carried_recognised_share=round(p["carried_recognised"] / p["carried_with_hand"], 3) if p["carried_with_hand"] else None),
        "per_task": {k: {"runs": v["runs"], "objects": v["objects"], "found": v["found"],
                         "change": dict(v["change"]), "pred": dict(v["pred"])} for k, v in sorted(per_task.items())},
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("runs_evaluated", "reconstruction_first_snapshot", "change_detection", "prediction")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

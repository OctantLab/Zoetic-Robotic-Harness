"""Replay many recorded task runs and add up the prediction record.

Reads only each listed run's public/ directory.  The list of runs is a JSON file
[{"run": <run dir>, "task": ..., "name": ...}, ...]; choosing which runs are finished
sensor-only runs needs host files and is done by host_eval/select_runs.py.

Usage:
  python -B -m scene_space.batch --runs <runs.json> --out <dir> [--workers 3]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed


def _one(job):
    from .adapters.harness_public import HarnessPublicRun
    from .replay import replay
    from .space import SpaceConfig
    t = time.time()
    try:
        adapter = HarnessPublicRun(os.path.join(job["run"], "public"))
        report, *_ = replay(adapter, job["out"], images=job.get("images", "key"), config=SpaceConfig(), quiet=True)
        return dict(job, ok=True, seconds=round(time.time() - t, 1), report=report)
    except Exception as e:
        return dict(job, ok=False, seconds=round(time.time() - t, 1), error="%s: %s" % (type(e).__name__, e),
                    trace=traceback.format_exc()[-1500:])


def aggregate(results):
    tot = Counter()
    per_task = {}
    for r in results:
        if not r.get("ok"):
            continue
        s = r["report"]["prediction_stats"]
        t = per_task.setdefault(r["task"], Counter())
        for c in (tot, t):
            c["runs"] += 1
            c["steps"] += r["report"]["steps"]
            c["motions"] += s["motions"]
            for k, v in s["motion_verdicts"].items():
                c["verdict:" + k] += v
            for k, v in s["contact_outcomes"].items():
                c["contact:" + k] += v
            for k, v in s["graze_outcomes"].items():
                c["graze:" + k] += v
            for k, v in s["unpredicted_events"].items():
                c["unpredicted:" + k] += v
            for k, v in s["close_table"].items():
                c["close:" + k] += v
            for k, v in s["reaction_guesses"].items():
                c["reaction:%s:agree" % k] += v.get("agree", 0)
                c["reaction:%s:disagree" % k] += v.get("disagree", 0)
            c["carried_events"] += s["carried_events"]
            c["static_snapshots"] += r["report"]["static_check"]["snapshots_without_action"]
            c["static_false_changes"] += r["report"]["static_check"]["false_changes"]
            c["static_blobs_compared"] += r["report"]["static_check"]["blobs_compared"]
    def rates(c):
        conf = sum(v for k, v in c.items() if k.startswith("contact:confirmed"))
        noeff = c["contact:no_visible_effect"]
        unp = sum(v for k, v in c.items() if k.startswith("unpredicted:"))
        g_conf = sum(v for k, v in c.items() if k.startswith("graze:confirmed"))
        g_no = c["graze:no_visible_effect"]
        return {"contact_predictions_checked": conf + noeff, "confirmed": conf, "no_visible_effect": noeff,
                "precision": None if conf + noeff == 0 else round(conf / (conf + noeff), 3),
                "solid_only": {"n": conf + noeff - g_conf - g_no,
                               "precision": None if conf + noeff - g_conf - g_no == 0 else
                               round((conf - g_conf) / (conf + noeff - g_conf - g_no), 3)},
                "unpredicted_events": unp,
                "recall": None if conf + unp == 0 else round(conf / (conf + unp), 3),
                "close": {k[6:]: v for k, v in c.items() if k.startswith("close:")}}
    return {"total": dict(tot), "total_rates": rates(tot),
            "per_task": {t: {"counts": dict(c), "rates": rates(c)} for t, c in sorted(per_task.items())}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="JSON list written by host_eval/select_runs.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--images", default="key")
    a = ap.parse_args(argv)
    with open(a.runs) as f:
        jobs = json.load(f)
    for j in jobs:
        j["out"] = os.path.join(a.out, "runs", "%s-%s" % (j["task"], j["name"]))
        j["images"] = a.images
    os.makedirs(a.out, exist_ok=True)
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            print("[%d/%d] %s %s %s %.0fs %s" % (n, len(jobs), r["task"], r["name"], "ok" if r["ok"] else "FAILED",
                                                  r["seconds"], r.get("error", "")), flush=True)
    results.sort(key=lambda r: (r["task"], r["name"]))
    with open(os.path.join(a.out, "batch-results.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    agg = aggregate(results)
    agg["runs_selected"] = len(jobs)
    agg["runs_failed"] = [{"task": r["task"], "name": r["name"], "error": r["error"]} for r in results if not r["ok"]]
    with open(os.path.join(a.out, "batch-summary.json"), "w") as f:
        json.dump(agg, f, ensure_ascii=False, indent=1)
    print(json.dumps({"total_rates": agg["total_rates"], "failed": len(agg["runs_failed"])}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

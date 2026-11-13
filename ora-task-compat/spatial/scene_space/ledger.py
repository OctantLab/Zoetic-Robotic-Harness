"""Reconcile predictions with what was observed afterwards, and keep score.

This is layer (c): the run's own record of which kinds of prediction held up.  The score
only uses what the model itself can see (the action's public outcome and the scene space's
own change detection), so it can run live in sensor-only mode and on a real robot.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List, Optional

import numpy as np

from .space import REAL_CHANGES

# which observed outcome agrees with which predicted reaction
AGREES = {
    "slide": {"moved"},
    "topple": {"toppled"},
    "slide_or_topple": {"moved", "toppled"},
    "topple_or_slip": {"moved", "toppled"},
    "pinned": {"held_in_place"},
    "blocked": {"held_in_place"},
    "blocked_or_heavy_slide": {"held_in_place", "moved"},
    "brush": {"unchanged", "moved"},
    "enters_gripper_gap": {"unchanged", "moved"},
}


class PredictionLedger:
    def __init__(self):
        self.entries: List[dict] = []
        self.blob_record: Dict[int, Counter] = defaultdict(Counter)
        self.kind_record: Dict[str, Counter] = defaultdict(Counter)

    # ------------------------------------------------------ layer (c) feedback
    def adjust(self, blob_id, guess):
        """Blend a prior reaction guess with this run's record for that lump and that kind."""
        out = dict(guess, basis=list(guess.get("basis", [])))
        rec = self.blob_record.get(blob_id)
        if rec:
            if rec["held_in_place"] >= 1 and rec["moved"] == 0 and out["kind"] in ("slide", "topple", "slide_or_topple"):
                out["kind"] = "blocked_or_heavy_slide"
                out["confidence"] = 0.5
                out["basis"].append("this run: lump #%d was contacted %d time(s) and did not move" % (blob_id, rec["held_in_place"]))
            elif rec["moved"] >= 1 and out["kind"] in ("blocked_or_heavy_slide",):
                out["kind"] = "slide"
                out["confidence"] = 0.55
                out["basis"].append("this run: lump #%d has moved when contacted %d time(s)" % (blob_id, rec["moved"]))
        k = self.kind_record.get(out["kind"])
        if k:
            n = k["agree"] + k["disagree"]
            if n:
                w = n / (n + 3.0)
                out["confidence"] = (1 - w) * out["confidence"] + w * (k["agree"] / n)
                out["basis"].append("this run: '%s' guesses agreed with the outcome %d of %d times" % (out["kind"], k["agree"], n))
        return out

    # ------------------------------------------------------------- reconcile
    @staticmethod
    def executed_fraction(action, arm):
        b, a, t = action.before.get(arm), action.after.get(arm), action.target_pose.get(arm)
        if b is None or a is None or t is None:
            return None
        d = np.asarray(t[:3]) - b.ee_pose_xyz_xyzw[:3]
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            return 1.0
        return float(np.clip((a.ee_pose_xyz_xyzw[:3] - b.ee_pose_xyz_xyzw[:3]) @ d / (L * L), 0, 1.05))

    def reconcile_motion(self, prediction: Optional[dict], action, changes: List[dict], step=None, carried=()):
        """Pair one motion prediction with the observed changes.  Returns the ledger entry."""
        arm = action.arms[0] if action.arms else None
        change_by_id = {c["id"]: c for c in changes}
        real = {c["id"]: c["change"] for c in changes
                if c["change"] in REAL_CHANGES and c.get("kind") != "robot_mount"}
        appeared = [c for c in changes if c["change"] == "appeared" and not c.get("near_robot")
                    and c.get("kind") != "robot_mount" and c.get("entered_voxels", 0) >= 3]
        entry = {"step": step, "action_id": action.action_id, "kind": "motion", "arm": arm, "tool": action.tool_name,
                 "status": action.status, "failure_code": action.failure_code, "arm_stalled": bool(action.stalled),
                 "observed_changes": {str(i): c for i, c in real.items()},
                 "observed_appeared": [c["id"] for c in appeared],
                 "pairs": [], "unpredicted": [], "verdict": None}
        if prediction is None:
            entry["verdict"] = "no_prediction"
            entry["changes_without_prediction"] = [{"id": i, "change": c} for i, c in real.items()]
            self.entries.append(entry)
            return entry
        frac = self.executed_fraction(action, arm)
        entry["executed_fraction"] = None if frac is None else round(frac, 3)
        entry["predicted_first"] = prediction.get("first_event")
        touching = set(prediction.get("touching_at_start") or []) | set(prediction.get("carried_ids") or []) | set(carried)
        # a carried object that was set down shows up as "the carried lump shrank / vanished and a
        # neighbour grew": that neighbour's change is the carried object arriving, not a surprise
        set_down = any(real.get(i) in ("shrunk", "vanished") for i in touching)
        predicted_ids = set()
        if not action.executed:
            entry["verdict"] = "not_executed"
            self.entries.append(entry)
            return entry
        events = [c for c in prediction["contacts"] if not c["at_start"]]
        if prediction.get("table") and not prediction["table"]["at_start"]:
            events = events + [prediction["table"]]
        for c in sorted(events, key=lambda c: c["at_fraction"]):
            pair = {"target": c["target"], "id": c.get("id"), "at_fraction": c["at_fraction"],
                    "margin_class": c.get("margin_class", "solid"),
                    "predicted_reaction": (c.get("reaction") or {}).get("kind"),
                    "predicted_confidence": (c.get("reaction") or {}).get("confidence")}
            reached_it = frac is None or c["at_fraction"] <= frac + 0.03
            if c["target"] == "table":
                if not reached_it and not action.stalled:
                    pair["outcome"] = "path_not_executed_that_far"
                else:
                    pair["outcome"] = "confirmed_stall" if action.stalled else "no_visible_effect"
                    pair["observed"] = "held_in_place" if action.stalled else "unchanged"
            else:
                predicted_ids.add(c["id"])
                ch = change_by_id.get(c["id"], {}).get("change")
                if c.get("blob_kind") == "robot_mount":
                    pair["outcome"] = "confirmed_stall" if action.stalled else "no_visible_effect"
                    pair["observed"] = "held_in_place" if action.stalled else "unchanged"
                elif ch in REAL_CHANGES:
                    pair["outcome"] = "confirmed_change"
                    pair["observed"] = "toppled" if ch == "toppled" else "moved"
                    pair["observed_change"] = ch
                elif not reached_it and not action.stalled:
                    pair["outcome"] = "path_not_executed_that_far"
                elif ch in (None, "not_observed", "merged"):
                    pair["outcome"] = "confirmed_stall" if action.stalled else "unverifiable"
                    if action.stalled:
                        pair["observed"] = "held_in_place"
                elif action.stalled:
                    pair["outcome"] = "confirmed_stall"
                    pair["observed"] = "held_in_place"
                else:
                    pair["outcome"] = "no_visible_effect"
                    pair["observed"] = "unchanged"
            if pair.get("observed") and pair.get("predicted_reaction") in AGREES:
                pair["reaction_agrees"] = pair["observed"] in AGREES[pair["predicted_reaction"]]
                self.kind_record[pair["predicted_reaction"]]["agree" if pair["reaction_agrees"] else "disagree"] += 1
            if pair.get("id") is not None and pair.get("observed") in ("moved", "toppled", "held_in_place"):
                self.blob_record[pair["id"]]["moved" if pair["observed"] != "held_in_place" else "held_in_place"] += 1
            entry["pairs"].append(pair)
        entry["carried"] = []
        for i, ch in real.items():
            if i in predicted_ids:
                continue
            if i in touching or (ch == "grew" and set_down):
                # the hand was already on / around this lump: it changing as the hand moves is the
                # expected consequence (carried, dragged or released), not a surprise
                entry["carried"].append({"id": i, "change": ch})
            else:
                entry["unpredicted"].append({"id": i, "change": ch})
        confirmed = [p for p in entry["pairs"] if p["outcome"].startswith("confirmed")]
        if action.stalled and not confirmed:
            entry["unpredicted"].append({"id": None, "change": "arm_stalled"})
        entry["verdict"] = ("hit" if confirmed else "miss" if entry["unpredicted"] else
                            "expected_carry" if entry["carried"] else
                            "false_alarm" if any(p["outcome"] == "no_visible_effect" for p in entry["pairs"]) else
                            "quiet_correct" if not entry["pairs"] else "unverifiable")
        self.entries.append(entry)
        return entry

    def reconcile_close(self, prediction: Optional[dict], action, step=None, arm=None):
        arm = arm or (action.arms[0] if action.arms else None)
        outcome = action.gripper_outcome.get(arm)
        observed = {"stalled_before_target": "meets_object", "reached_target": "closes_on_nothing"}.get(outcome)
        entry = {"step": step, "action_id": action.action_id, "kind": "close", "arm": arm, "tool": action.tool_name,
                 "predicted": None if prediction is None else prediction.get("expect"),
                 "predicted_confidence": None if prediction is None else prediction.get("confidence"),
                 "between_fingers": None if prediction is None else prediction.get("between_fingers"),
                 "gripper_outcome": outcome, "observed": observed}
        if prediction is None or observed is None or prediction.get("expect") == "unknown":
            entry["verdict"] = "unverifiable"
        else:
            entry["verdict"] = "agree" if prediction["expect"] == observed else "disagree"
        self.entries.append(entry)
        return entry

    # ----------------------------------------------------------------- stats
    def stats(self):
        m = [e for e in self.entries if e["kind"] == "motion"]
        c = [e for e in self.entries if e["kind"] == "close"]
        pairs = [p for e in m for p in e["pairs"]]
        out = {
            "motions": len(m),
            "motion_verdicts": dict(Counter(e["verdict"] for e in m)),
            "contact_predictions": len(pairs),
            "contact_outcomes": dict(Counter(p["outcome"] for p in pairs)),
            "unpredicted_events": dict(Counter(u["change"] for e in m for u in e["unpredicted"])),
            "changes_during_motions_without_a_plan": sum(len(e.get("changes_without_prediction", [])) for e in m),
            "reaction_guesses": {k: dict(v) for k, v in self.kind_record.items()},
            "closes": len(c),
            "close_table": dict(Counter("%s->%s" % (e["predicted"], e["observed"]) for e in c)),
        }
        solid = [p for p in pairs if p.get("margin_class") != "graze"]
        sc = sum(1 for p in solid if p["outcome"].startswith("confirmed"))
        sn = sum(1 for p in solid if p["outcome"] == "no_visible_effect")
        out["solid_contact_precision"] = None if sc + sn == 0 else round(sc / (sc + sn), 3)
        out["solid_contact_n"] = sc + sn
        out["graze_outcomes"] = dict(Counter(p["outcome"] for p in pairs if p.get("margin_class") == "graze"))
        out["carried_events"] = sum(len(e.get("carried", [])) for e in m)
        conf = sum(1 for p in pairs if p["outcome"].startswith("confirmed"))
        noeff = sum(1 for p in pairs if p["outcome"] == "no_visible_effect")
        unp = sum(len(e["unpredicted"]) for e in m)
        out["contact_precision"] = None if conf + noeff == 0 else round(conf / (conf + noeff), 3)
        out["event_recall"] = None if conf + unp == 0 else round(conf / (conf + unp), 3)
        out["sample_sizes"] = {"precision_n": conf + noeff, "recall_n": conf + unp}
        return out

    def save(self, path):
        with open(path, "w") as f:
            for e in self.entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

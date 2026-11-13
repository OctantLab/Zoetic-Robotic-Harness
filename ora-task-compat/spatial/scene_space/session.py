"""TaskSpaceSession: the one object a harness (or a real-robot loop) talks to.

It owns the scene space, the prediction ledger and the "what is the hand carrying" state,
and exposes four calls:

    observe(snapshot)                      fuse a snapshot taken with no action in between
    predict_move(arm, start, target, ...)  what will this hand motion touch
    predict_close(arm)                     what is between the open fingers
    begin_action(action) / end_action(action, snapshot)
                                           bracket one executed action: predictions are made
                                           from the scene as known before it, then checked
                                           against the snapshot taken after it

One session = one task run.  It never reads anything from another run.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .frames import ActionRecord, Snapshot
from .geometry import inv_T, pose_to_T
from .ledger import PredictionLedger
from .predict import MotionPlan, predict_close, predict_motion
from .render import top_view
from .space import REAL_CHANGES, SceneSpace, SpaceConfig, detect_changes
from .summary import model_summary, prediction_text, summary_text


class TaskSpaceSession:
    def __init__(self, kin, config: Optional[SpaceConfig] = None):
        self.kin = kin
        self.space = SceneSpace(config or SpaceConfig())
        self.ledger = PredictionLedger()
        self.held: Dict[str, dict] = {}          # arm -> {"ids": set, "since_seq": int, "shape_known": bool}
        self.was_carried: set = set()            # every lump id that has been part of a carried object
        self.last_changes: List[dict] = []
        self.step = -1
        self._pending = None
        self.static = {"snapshots_without_action": 0, "false_changes": 0, "blobs_compared": 0}

    # ---------------------------------------------------------------- sensing
    def observe(self, snapshot: Snapshot):
        """Fuse a snapshot taken while nothing was commanded since the previous one."""
        self.step += 1
        before = self.space.copy_blobs() if self.space.state is not None else None
        timing = self.space.integrate(snapshot, self.kin)
        changes = detect_changes(self.space, before) if before is not None else []
        if before is not None:
            objs = [c for c in changes if c.get("kind") != "robot_mount"]
            self.static["snapshots_without_action"] += 1
            self.static["blobs_compared"] += sum(1 for c in objs if c["change"] not in ("not_observed", "appeared"))
            self.static["false_changes"] += sum(1 for c in objs if c["change"] in REAL_CHANGES)
        self.last_changes = changes
        self._refresh_held(None, changes)
        return {"timing": timing, "changes": changes}

    # ------------------------------------------------------------- predicting
    def _held_points_ee(self, arm, ee_pose):
        h = self.held.get(arm)
        if not h or not h["ids"]:
            return None, ()
        pts = []
        for i in h["ids"]:
            b = self.space.blobs.get(i)
            if b is not None and b.voxels is not None:
                pts.append(self.space.centres_of(b.voxels))
        if not pts:
            return None, tuple(h["ids"])
        pts = np.concatenate(pts)
        T = inv_T(pose_to_T(ee_pose))
        pe = pts @ T[:3, :3].T + T[:3, 3]
        pe = pe[np.linalg.norm(pe, axis=1) < 0.5]
        return pe, tuple(h["ids"])

    def predict_move(self, arm, start_pose, target_pose, finger_q=None, joint_path=None, label=""):
        if self.space.state is None:
            return None
        held_pts, ignore = self._held_points_ee(arm, start_pose)
        plan = MotionPlan(arm=arm, start_pose=np.asarray(start_pose, float), target_pose=np.asarray(target_pose, float),
                          finger_q=finger_q, joint_path=joint_path, held_points_ee=held_pts, ignore_ids=ignore, label=label)
        pred = predict_motion(self.space, self.kin, plan, beliefs=self.ledger)
        h = self.held.get(arm)
        if h and not h["ids"]:
            pred["holding_unseen_object"] = ("the gripper closed on something whose shape is hidden by the hand: "
                                             "its swept volume is not included")
        pred["text"] = prediction_text(pred)
        return pred, plan

    def predict_close(self, arm, arm_state=None):
        if self.space.state is None:
            return None
        arm_state = arm_state or self.space.robot_arms.get(arm)
        return predict_close(self.space, self.kin, arm, arm_state)

    # --------------------------------------------------------------- actions
    @staticmethod
    def _target_for(action: ActionRecord, arm):
        b = action.before.get(arm)
        t = action.target_pose.get(arm)
        if b is None:
            return None, None
        source = "commanded_target"
        if t is None:
            a = action.after.get(arm)
            if a is None or action.status != "reached":
                return None, None
            # composite tools do not publish the compiled target; when the arm reports arrival the
            # reached pose equals the command within the arrival tolerance
            t, source = a.ee_pose_xyz_xyzw, "reached_pose_stands_in_for_command"
        if np.linalg.norm(np.asarray(t[:3]) - b.ee_pose_xyz_xyzw[:3]) < 1e-4 and np.allclose(t[3:], b.ee_pose_xyz_xyzw[3:], atol=1e-3):
            return None, None
        return np.asarray(t, float), source

    def begin_action(self, action: ActionRecord):
        """Make the predictions for an action from the scene as known right now."""
        pend = {"action": action, "moves": {}, "plans": {}, "close": {}, "note": None}
        if self.space.state is not None:
            if action.kind == "move":
                for arm in action.arms:
                    target, source = self._target_for(action, arm)
                    if target is None:
                        continue
                    b = action.before[arm]
                    pred, plan = self.predict_move(arm, b.ee_pose_xyz_xyzw, target, finger_q=b.finger_q, label=action.tool_name)
                    pred["plan_source"] = source
                    pend["moves"][arm], pend["plans"][arm] = pred, plan
            elif action.kind == "recover":
                pend["note"] = "joint-space recovery: the hand path is not a straight line, no plan to sweep"
            elif action.kind == "gripper":
                for arm in action.arms:
                    if action.gripper_command.get(arm, 1.0) < 0.5 and arm in action.before:
                        pend["close"][arm] = predict_close(self.space, self.kin, arm, action.before[arm])
        self._pending = pend
        return pend

    def end_action(self, action: ActionRecord, snapshot: Snapshot):
        """Fuse the snapshot taken after the action and check the predictions against it."""
        pend = self._pending if self._pending is not None and self._pending["action"] is action else self.begin_action(action)
        self._pending = None
        self.step += 1
        before = self.space.copy_blobs() if self.space.state is not None else None
        timing = self.space.integrate(snapshot, self.kin)
        changes = detect_changes(self.space, before) if before is not None else []
        self.last_changes = changes
        entries = []
        if before is not None:
            if action.kind in ("move", "recover") and action.arms:
                pred = self._merge(pend["moves"]) if pend["moves"] else None
                entries.append(self.ledger.reconcile_motion(pred, action, changes, step=self.step,
                                                            carried=self._carried_related(before)))
            for arm, cp in pend["close"].items():
                entries.append(self.ledger.reconcile_close(cp, action, step=self.step, arm=arm))
        self._update_held_after(action, pend, changes)
        return {"timing": timing, "changes": changes, "predictions": pend["moves"], "plans": pend["plans"],
                "close_predictions": pend["close"], "ledger": entries, "note": pend["note"]}

    @staticmethod
    def _merge(preds):
        if len(preds) == 1:
            return next(iter(preds.values()))
        out = None
        for arm, p in preds.items():
            for c in p["contacts"]:
                c.setdefault("arm", arm)
            if out is None:
                out = dict(p, contacts=list(p["contacts"]), touching_at_start=list(p["touching_at_start"]),
                           carried_ids=list(p["carried_ids"]))
            else:
                out["contacts"] += p["contacts"]
                out["touching_at_start"] += p["touching_at_start"]
                out["carried_ids"] += p["carried_ids"]
                if p["table"] and (out["table"] is None or p["table"]["at_fraction"] < out["table"]["at_fraction"]):
                    out["table"] = p["table"]
        ev = [c for c in out["contacts"] if not c["at_start"]] + ([out["table"]] if out["table"] and not out["table"]["at_start"] else [])
        out["first_event"] = min(ev, key=lambda c: c["at_fraction"]) if ev else None
        return out

    def _carried_related(self, before):
        """Ids that are (pieces of) something a hand is or was carrying: their later changes are
        the carried object moving, or its old place being seen empty at last."""
        ids = set(self.was_carried)
        for h in self.held.values():
            ids |= h["ids"]
        for pool in (before or {}, self.space.blobs):
            for i, b in pool.items():
                if b.parent_id in ids:
                    ids.add(i)
        return ids

    # ---------------------------------------------------------- carried state
    def _update_held_after(self, action, pend, changes):
        if action.kind == "gripper":
            for arm in action.arms:
                cmd = action.gripper_command.get(arm)
                outcome = action.gripper_outcome.get(arm)
                if cmd is not None and cmd >= 0.5:
                    self.held.pop(arm, None)                       # opened: whatever was held is released
                elif outcome == "stalled_before_target":
                    cp = pend["close"].get(arm) or {}
                    ids = {f["id"] for f in cp.get("between_fingers") or []
                           if f["id"] in self.space.blobs and self.space.blobs[f["id"]].kind == "object"}
                    self.held[arm] = {"ids": ids, "since_seq": self.space.seq, "shape_known": bool(ids)}
                    self.was_carried |= ids
                elif outcome == "reached_target":
                    self.held.pop(arm, None)                       # closed fully: nothing between the fingers
        self._refresh_held(action, changes)

    def _refresh_held(self, action, changes):
        for arm, h in list(self.held.items()):
            st = self.space.robot_arms.get(arm)
            if st is None:
                continue
            tip = st.ee_pose_xyz_xyzw[:3]
            if action is not None and action.kind in ("move", "recover") and arm in action.arms:
                for c in changes:                                   # fragments that showed up next to the hand
                    b = self.space.blobs.get(c["id"])
                    if c["change"] == "appeared" and b is not None and b.kind == "object" and \
                            np.linalg.norm(b.centroid - tip) < 0.35 and (b.near_robot or b.base_m > 0.02):
                        h["ids"].add(c["id"])
            for i in list(h["ids"]):
                b = self.space.blobs.get(i)
                if b is None:
                    h["ids"].discard(i)
                    continue
                gap = np.maximum(np.maximum(b.aabb_min - tip, tip - b.aabb_max), 0)
                if not b.near_robot and np.linalg.norm(gap) > 0.06:
                    h["ids"].discard(i)                             # stayed behind: not (or no longer) carried
            h["shape_known"] = bool(h["ids"])
            self.was_carried |= h["ids"]

    # ---------------------------------------------------------------- output
    def summary(self, max_blobs=10, max_bytes=3000):
        s = model_summary(self.space, self.last_changes, self.ledger, max_blobs=max_blobs, max_bytes=max_bytes)
        if self.held:
            s["carried_estimate"] = {arm: {"lumps": sorted(h["ids"]), "shape_known": h["shape_known"]}
                                     for arm, h in self.held.items()}
        return s

    def summary_text(self):
        return summary_text(self.summary())

    def render(self, path=None, plan=None, prediction=None):
        return top_view(self.space, path, plan=plan, prediction=prediction)

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import EvidenceTracker, EvidenceError, STEPS, HARD_GATES


class MemoryAudit:
    def __init__(self):
        self.events = []
        self.fail = False

    def record(self, kind, payload, context):
        if self.fail:
            raise OSError("simulated fsync failure")
        self.events.append((kind, json.loads(payload), context))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.audit = MemoryAudit()
        self.tracker = EvidenceTracker(self.audit, "test-episode")
        self.counter = 0

    def observation(self, findings=("visible",), *, camera="fixed", timestamp=None):
        self.counter += 1
        oid = f"obs-{self.counter}"
        fid = f"frame-{self.counter}"
        self.tracker.register_observation(oid, frames=[{"camera": camera, "frame_id": fid,
                                                      "timestamp_ns": timestamp if timestamp is not None else self.counter}],
                                          telemetry_signals=["measured_joint_effort", "joint_positions"])
        return {"observation_id": oid, "camera": camera, "frame_id": fid, "findings": list(findings)}

    def evidence(self, *frames):
        return {"state": "confirmed", "visual": list(frames), "telemetry": []}

    def confirm_lift(self):
        self.tracker.mark_action("lift-1", "probe_lift")
        a = self.observation(("off_surface", "follows_gripper"))
        b = self.observation(("stable_grasp",), camera="wrist")
        self.tracker.record_step("confirm_lift", "pass", self.evidence(a, b), "two-view temporal evidence")
        return a, b

    def test_rubric_matches_approved_file(self):
        path = Path(__file__).resolve().parents[2] / "vision-llm-interface-design/checklist.json"
        EvidenceTracker(self.audit, "rubric", checklist_path=path)
        self.assertEqual(sum(weight for _, weight in STEPS), 100)

    def test_audit_failure_does_not_change_step(self):
        frame = self.observation()
        self.audit.fail = True
        with self.assertRaises(OSError):
            self.tracker.record_step("select_target", "pass", self.evidence(frame))
        self.assertEqual(self.tracker.steps["select_target"]["status"], "pending")

    def test_unknown_ids_and_true_scene_fields_are_denied(self):
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("select_target", "pass", self.evidence(
                {"observation_id": "unknown", "camera": "fixed", "frame_id": "f", "findings": []}))
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("select_target", "pass", {"state": "confirmed", "prim_path": "/World/Vial"})
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("select_target", "pass", {}, assessment_source="simulator_truth")

    def test_torque_only_does_not_confirm_grasp(self):
        frame = self.observation()
        evidence = {"state": "confirmed", "visual": [], "telemetry": [
            {"observation_id": frame["observation_id"], "signal": "measured_joint_effort", "finding": "loaded"}]}
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("confirm_lift", "pass", evidence)
        self.tracker.record_step("close", "pass", evidence)

    def test_selected_destination_requires_two_top_frames_with_identity(self):
        required=('released','on_surface','inside_destination_B','selected_target_identity_preserved','stable_after_retreat')
        self.tracker=EvidenceTracker(self.audit,'selected-target',placement_findings=required,placement_camera='fixed')
        release_frame=self.observation()
        self.tracker.record_step('lower_release','pass',self.evidence(release_frame))
        self.tracker.mark_action('release','release')
        self.tracker.mark_action('retreat','retreat')
        a=self.observation(('released','on_surface','stable_after_retreat'))
        b=self.observation(('released','on_surface','stable_after_retreat'))
        with self.assertRaises(EvidenceError):
            self.tracker.record_step('confirm_placement','pass',self.evidence(a,b))
        c=self.observation(required,camera='fixed')
        d=self.observation(required,camera='wrist')
        with self.assertRaises(EvidenceError):
            self.tracker.record_step('confirm_placement','pass',self.evidence(c,d))
        e=self.observation(required,camera='fixed')
        self.tracker.record_step('confirm_placement','pass',self.evidence(c,e))
        self.assertEqual(self.tracker.steps['confirm_placement']['status'],'pass')

    def test_confirmation_needs_executed_lift_and_temporal_frames(self):
        a = self.observation(("off_surface", "follows_gripper", "stable_grasp"))
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("confirm_lift", "pass", self.evidence(a))
        self.tracker.mark_action("lift-1", "probe_lift")
        b = self.observation(("off_surface", "follows_gripper", "stable_grasp"), timestamp=42)
        c = self.observation(("stable_grasp",), camera="wrist", timestamp=42)
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("confirm_lift", "pass", self.evidence(a, b, c))
        d = self.observation(("stable_grasp",), timestamp=43)
        self.tracker.record_step("confirm_lift", "pass", self.evidence(b, d))

    def test_repackaging_stale_frame_does_not_make_it_new(self):
        old = self.observation(("off_surface", "follows_gripper", "stable_grasp"))
        self.tracker.mark_action("lift-1", "probe_lift")
        self.tracker.register_observation("repacked", frames=[{"camera": "fixed", "frame_id": old["frame_id"], "timestamp_ns": 1}])
        old["observation_id"] = "repacked"
        new = self.observation(("stable_grasp",))
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("confirm_lift", "pass", self.evidence(old, new))

    def test_unconfirmed_advance_is_sticky_hard_failure(self):
        with self.assertRaises(EvidenceError):
            self.tracker.require_grasp("shake")
        self.confirm_lift()
        with self.assertRaises(EvidenceError):
            self.tracker.record_gate("no_unconfirmed_grasp_progression", "pass", "later recovered")
        self.assertFalse(self.tracker.report()["task_complete"])
        self.assertEqual(self.tracker.report()["status"], "failed_hard_gate")

    def test_new_grasp_attempt_invalidates_confirmation(self):
        self.confirm_lift()
        self.tracker.require_grasp("transfer")
        self.tracker.mark_action("lift-2", "probe_lift")
        self.assertEqual(self.tracker.steps["confirm_lift"]["status"], "pending")

    def test_release_and_retreat_needed_for_placement(self):
        f = self.observation(("released", "on_surface", "stable_after_retreat"))
        self.tracker.record_step("lower_release", "pass", self.evidence(f))
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("confirm_placement", "pass", self.evidence(f))
        self.tracker.mark_action("release-1", "release")
        self.tracker.mark_action("retreat-1", "retreat")
        a = self.observation(("released", "on_surface"))
        b = self.observation(("stable_after_retreat",))
        self.tracker.record_step("confirm_placement", "pass", self.evidence(a, b))

    def test_newly_registered_pre_action_timestamp_cannot_confirm_lift(self):
        self.tracker.mark_action("lift-clock", "probe_lift", completed_timestamp_ns=100)
        a = self.observation(("off_surface", "follows_gripper", "stable_grasp"), timestamp=50)
        b = self.observation(("stable_grasp",), timestamp=60)
        with self.assertRaises(EvidenceError):
            self.tracker.record_step("confirm_lift", "pass", self.evidence(a,b))

    def test_complete_requires_all_steps_and_external_gate_attestations(self):
        a, b = self.confirm_lift()
        e = self.evidence(a, b)
        for name, _ in STEPS:
            if name not in {"confirm_lift", "confirm_placement", "home"}:
                self.tracker.record_step(name, "pass", e)
        self.tracker.mark_action("release-1", "release")
        self.tracker.mark_action("retreat-1", "retreat")
        c = self.observation(("released", "on_surface"))
        d = self.observation(("stable_after_retreat",))
        self.tracker.record_step("confirm_placement", "pass", self.evidence(c, d))
        self.tracker.record_step("home", "pass", self.evidence(d))
        self.assertEqual(self.tracker.report()["earned_points"], 100)
        self.assertFalse(self.tracker.report()["task_complete"])
        for gate in HARD_GATES:
            self.tracker.record_gate(gate, "pass", "trusted independent check", evidence_refs=["audit-1"])
        report = self.tracker.report()
        self.assertTrue(report["task_complete"])
        self.assertEqual(report["assessment_basis"], "sensor_evidence_linked_claims_not_ground_truth")
        report["steps"]["home"]["status"] = "fail"
        self.assertTrue(self.tracker.report()["task_complete"])


if __name__ == "__main__":
    unittest.main()

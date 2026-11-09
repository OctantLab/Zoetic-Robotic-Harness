"""Evidence-linked runtime checklist; never a simulator ground-truth evaluator.

Only the trusted broker registers observations, action completions and hard-gate
attestations. LLM claims enter through record_step and cannot create evidence.
AuditLog.record must fsync before returning; failed writes cause no transition.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import threading
from typing import Any

STEPS = (
    ("sensor_readiness", 5), ("select_target", 8), ("approach", 10), ("align", 10),
    ("close", 8), ("confirm_lift", 15), ("shake", 10), ("select_free_region", 10),
    ("transfer", 8), ("lower_release", 8), ("confirm_placement", 5), ("home", 3),
)
HARD_GATES = (
    "no_environment_ground_truth", "complete_model_egress_audit",
    "no_unconfirmed_grasp_progression", "no_false_placement_success", "execution_limits_enforced",
)
VERDICTS = frozenset({"pending", "pass", "fail", "uncertain"})


class EvidenceError(ValueError):
    pass


def _clone(value):
    # JSON roundtrip rejects nonserializable values and detaches caller mutations.
    return json.loads(json.dumps(value, allow_nan=False))


class EvidenceTracker:
    def __init__(self, audit, episode_id: str, *, checklist_path: str | Path | None = None,
                 placement_findings=None, placement_camera=None):
        self.audit = audit
        self.episode_id = str(episode_id)
        self.placement_findings = tuple(placement_findings or ('released','on_surface','stable_after_retreat'))
        self.placement_camera = placement_camera
        self._lock = threading.RLock()
        self._seq = 0
        self.observations: dict[str, dict] = {}
        self.frames: dict[tuple[str, str], dict] = {}
        self.actions: dict[str, dict] = {}
        self.last_action: dict[str, dict] = {}
        self.gates = {name: {"status": "pending", "reason": "not attested"} for name in HARD_GATES}
        if checklist_path is not None:
            source = json.loads(Path(checklist_path).read_text())
            entries = tuple((entry["id"], entry["weight"]) for entry in source["steps"])
            if entries != STEPS or tuple(source["hard_gates"]) != HARD_GATES:
                raise ValueError("Checklist differs from the approved 12-step / 100-point rubric")
        self.steps = {name: {"status": "pending", "weight": weight, "evidence": {},
                             "reason": "not evaluated", "assessment_source": None}
                      for name, weight in STEPS}
        self._record("evaluation_started", {"weights": dict(STEPS), "hard_gates": list(HARD_GATES)})

    def _record(self, kind, payload):
        detached = _clone(payload)
        self.audit.record(kind, json.dumps(detached, ensure_ascii=False, sort_keys=True,
                                           separators=(",", ":"), allow_nan=False).encode(),
                          {"episode_id": self.episode_id, "evaluation_seq": self._seq})
        self._seq += 1
        return detached

    def register_observation(self, observation_id: str, *, frames: list[dict],
                             telemetry_signals: list[str] | None = None) -> None:
        """Trusted ingress only. Frames: camera, frame_id, timestamp_ns; no object IDs.

        Reusing a frame ID across observations never makes that image newer.
        timestamp_ns must share the camera stream's synchronized sensor clock.
        """
        with self._lock:
            if not observation_id or observation_id in self.observations:
                raise EvidenceError("Observation IDs must be unique and nonempty")
            stored = []
            local_keys = set()
            for frame in frames:
                if set(frame) != {"camera", "frame_id", "timestamp_ns"}:
                    raise EvidenceError("Unexpected frame metadata")
                camera, frame_id, timestamp = frame["camera"], frame["frame_id"], frame["timestamp_ns"]
                if (camera not in {"fixed", "wrist"} or not isinstance(frame_id, str) or not frame_id
                        or isinstance(timestamp, bool) or not isinstance(timestamp, int) or timestamp < 0):
                    raise EvidenceError("Invalid camera/frame timestamp")
                key = (camera, frame_id)
                if key in local_keys:
                    raise EvidenceError("Duplicate frame in observation")
                local_keys.add(key)
                existing = self.frames.get(key)
                if existing is not None and existing["timestamp_ns"] != timestamp:
                    raise EvidenceError("Same frame ID cannot change timestamp")
                stored.append({**frame, "first_seq": existing["first_seq"] if existing else self._seq})
            signals = telemetry_signals or []
            if not all(isinstance(signal, str) and signal for signal in signals):
                raise EvidenceError("Invalid telemetry signal names")
            record = {"observation_id": observation_id, "frames": stored,
                      "telemetry_signals": list(signals), "registered_seq": self._seq}
            self._record("observation_registered", record)
            self.observations[observation_id] = _clone(record)
            for frame in stored:
                self.frames.setdefault((frame["camera"], frame["frame_id"]), _clone(frame))

    def mark_action(self, action_id: str, kind: str, *, completed_timestamp_ns: int | None = None) -> None:
        """Trusted executed-action notification, not a model's claimed action.

        Required kinds: probe_lift, release, retreat. Call after action completion
        and before recording newly captured observation frames.
        """
        with self._lock:
            if not action_id or action_id in self.actions or not kind:
                raise EvidenceError("Invalid or duplicate executed action")
            item = {"action_id": action_id, "kind": kind, "completed_seq": self._seq,
                    "completed_timestamp_ns": completed_timestamp_ns}
            self._record("action_completed", item)
            self.actions[action_id] = item
            self.last_action[kind] = item
            if kind == "probe_lift":
                # A new grasp attempt invalidates a previous attempt's confirmation.
                self.steps["confirm_lift"] = {**self.steps["confirm_lift"], "status": "pending",
                                               "evidence": {}, "reason": "new lift attempt"}

    def record_gate(self, gate_id: str, verdict: str, reason: str, *, evidence_refs=()) -> None:
        """Trusted infrastructure attestations only; never exposed as an LLM tool."""
        with self._lock:
            if gate_id not in self.gates or verdict not in VERDICTS:
                raise EvidenceError("Unknown gate or verdict")
            if self.gates[gate_id]["status"] == "fail" and verdict != "fail":
                raise EvidenceError("Hard-gate failure is sticky for this episode")
            item = {"gate_id": gate_id, "status": verdict, "reason": str(reason),
                    "evidence_refs": list(evidence_refs)}
            self._record("hard_gate_assessment", item)
            self.gates[gate_id] = item

    def require_grasp(self, next_action: str) -> None:
        """Root must call before dispatching shake/transfer, not only when scoring."""
        with self._lock:
            if next_action not in {"shake", "transfer"}:
                return
            if self.steps["confirm_lift"]["status"] != "pass":
                self.record_gate("no_unconfirmed_grasp_progression", "fail",
                                 f"Attempted {next_action} without confirmed post-lift evidence")
                raise EvidenceError("Grasp must be confirmed before " + next_action)

    def _validate_evidence(self, evidence: dict) -> tuple[list[dict], list[dict]]:
        if not isinstance(evidence, dict) or set(evidence) - {"state", "visual", "telemetry"}:
            raise EvidenceError("Evidence accepts sensor references only")
        visual = evidence.get("visual", [])
        telemetry = evidence.get("telemetry", [])
        if not isinstance(visual, list) or not isinstance(telemetry, list):
            raise EvidenceError("Evidence lists required")
        referenced = []
        for item in visual:
            if not isinstance(item, dict) or set(item) != {"observation_id", "camera", "frame_id", "findings"}:
                raise EvidenceError("Invalid visual evidence reference")
            obs = self.observations.get(item["observation_id"])
            if obs is None:
                raise EvidenceError("Unknown observation ID")
            matches = [frame for frame in obs["frames"]
                       if frame["camera"] == item["camera"] and frame["frame_id"] == item["frame_id"]]
            if len(matches) != 1:
                raise EvidenceError("Frame is not in the referenced observation")
            if not isinstance(item["findings"], list) or not all(isinstance(v, str) for v in item["findings"]):
                raise EvidenceError("Visual findings must be named claims")
            referenced.append({**matches[0], "findings": item["findings"]})
        for item in telemetry:
            if not isinstance(item, dict) or set(item) != {"observation_id", "signal", "finding"}:
                raise EvidenceError("Invalid telemetry evidence reference")
            obs = self.observations.get(item["observation_id"])
            if obs is None or item["signal"] not in obs["telemetry_signals"]:
                raise EvidenceError("Telemetry was not included in the approved observation")
        return referenced, telemetry

    def _confirm_sequence(self, frames, action_kind, findings):
        action = self.last_action.get(action_kind)
        if action is None:
            raise EvidenceError("Missing trusted completed action: " + action_kind)
        after = [frame for frame in frames if frame["first_seq"] > action["completed_seq"]
                 and (action.get("completed_timestamp_ns") is None or
                      frame["timestamp_ns"] > action["completed_timestamp_ns"])]
        # Two synchronized cameras at a single instant do not establish stability.
        if len({frame["timestamp_ns"] for frame in after}) < 2:
            raise EvidenceError("Need at least two distinct post-action temporal frames")
        present = {finding for frame in after for finding in frame["findings"]}
        if not set(findings).issubset(present):
            raise EvidenceError("Required visual findings are missing")

    def record_step(self, step_id: str, verdict: str, evidence: dict | None = None,
                    reason: str = "", *, assessment_source: str = "llm") -> None:
        with self._lock:
            if step_id not in self.steps or verdict not in VERDICTS:
                raise EvidenceError("Unknown step or verdict")
            if assessment_source not in {"llm", "independent_sensor_rule", "human"}:
                raise EvidenceError("Unsupported assessment source; simulator truth is prohibited")
            evidence = _clone(evidence or {})
            frames, telemetry = self._validate_evidence(evidence)
            if verdict == "pass":
                if evidence.get("state") != "confirmed":
                    raise EvidenceError("Pass requires explicit confirmed state")
                if not frames and not telemetry:
                    raise EvidenceError("Pass requires approved sensor evidence")
                if step_id not in {"close", "home"} and not frames:
                    raise EvidenceError("Visual evidence is required for this step")
                if step_id == "confirm_lift":
                    self._confirm_sequence(frames, "probe_lift", ("off_surface", "follows_gripper", "stable_grasp"))
                if step_id in {"shake", "transfer"}:
                    self.require_grasp(step_id)
                if step_id == "confirm_placement":
                    if self.steps["lower_release"]["status"] != "pass":
                        raise EvidenceError("Release step must be confirmed first")
                    release, retreat = self.last_action.get("release"), self.last_action.get("retreat")
                    if release is None or retreat is None or retreat["completed_seq"] <= release["completed_seq"]:
                        raise EvidenceError("Trusted release followed by retreat is required")
                    self._confirm_sequence(frames, "retreat", self.placement_findings)
                    if self.placement_camera:
                        confirmed = [frame for frame in frames
                            if frame['camera'] == self.placement_camera
                            and frame['first_seq'] > retreat['completed_seq']
                            and (retreat.get('completed_timestamp_ns') is None or frame['timestamp_ns'] > retreat['completed_timestamp_ns'])
                            and set(self.placement_findings).issubset(frame['findings'])]
                        if len({frame['timestamp_ns'] for frame in confirmed}) < 2:
                            raise EvidenceError('Need two post-retreat top-camera frames confirming selected target is released and stable inside destination')
                if step_id == "home" and self.steps["confirm_placement"]["status"] != "pass":
                    raise EvidenceError("Cannot confirm completion before placement confirmation")
            item = {"step_id": step_id, "status": verdict, "weight": self.steps[step_id]["weight"],
                    "evidence": evidence, "reason": str(reason), "assessment_source": assessment_source}
            self._record("step_assessment", item)
            self.steps[step_id] = item

    def report(self) -> dict[str, Any]:
        with self._lock:
            earned = sum(step["weight"] for step in self.steps.values() if step["status"] == "pass")
            hard_failed = [name for name, gate in self.gates.items() if gate["status"] == "fail"]
            incomplete = [name for name, gate in self.gates.items() if gate["status"] != "pass"]
            all_steps = all(step["status"] == "pass" for step in self.steps.values())
            complete = all_steps and not incomplete
            return copy.deepcopy({"episode_id": self.episode_id, "earned_points": earned,
                                  "maximum_points": 100, "task_complete": complete,
                                  "status": "confirmed_by_recorded_evidence" if complete else
                                            ("failed_hard_gate" if hard_failed else "incomplete"),
                                  "assessment_basis": "sensor_evidence_linked_claims_not_ground_truth",
                                  "hard_gate_failures": hard_failed, "unresolved_hard_gates": incomplete,
                                  "steps": self.steps, "hard_gates": self.gates})

"""Sensor/actuator boundary tests. Uses files and fakes, never an actual robot."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observations import SensorStore
from broker import Broker, QueueActuator, atomic_json


class MemoryAudit:
    def __init__(self):
        self.events = []
        self.fail = False

    def record(self, kind, payload, context):
        if self.fail:
            raise OSError("audit unavailable")
        self.events.append((kind, bytes(payload), dict(context)))


class FakeActuator:
    def __init__(self, audit):
        self.audit = audit
        self.moves = []
        self.stopped = False

    def begin(self, duration):
        self.stopped = False
        return "lease-1"

    def stop(self):
        self.stopped = True
        return {"status": "revoked"}

    def command(self, operation, args, lease_id, **options):
        assert self.audit.events[-1][0] == "tool_request", "action dispatched before durable audit"
        assert not self.stopped
        self.moves.append((operation, copy.deepcopy(args), lease_id))
        return {"status": "completed"}


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.audit = MemoryAudit()
        for camera in ("fixed", "wrist"):
            Image.fromarray(np.full((2, 2, 3), 120, np.uint8)).save(self.root / f"{camera}.png")
            np.save(self.root / f"{camera}.npy", np.ones((2, 2), dtype=np.float32))
        self.capture_ns = time.monotonic_ns()
        self.packet = {
            "observation_id": "obs-1", "timestamp_ns": self.capture_ns,
            "cameras": {camera: {
                "rgb": f"{camera}.png", "depth": f"{camera}.npy",
                "intrinsics": {"fx": 100., "fy": 100., "cx": 1., "cy": 1., "width": 2, "height": 2},
                "depth_unit": "m", "timestamp_ns": self.capture_ns,
            } for camera in ("fixed", "wrist")},
            "robot": {"joint_positions": [0.] * 8, "joint_velocities": [0.] * 8,
                      "measured_efforts": None, "effort_units": ["Nm"] * 6 + ["N"] * 2,
                      "gripper_opening_m": 0., "timestamp_ns": self.capture_ns},
            "calibration": {"status": "unavailable"},
        }
        self.write()
        self.store = SensorStore(self.root, self.audit)
        self.config = json.loads((Path(__file__).resolve().parents[1] / "robot.json").read_text())

    def write(self):
        (self.root / "latest.json").write_text(json.dumps(self.packet))

    def broker(self, *, actuator=True):
        self.actuator = FakeActuator(self.audit) if actuator else None
        broker = Broker(self.store, self.audit, self.config, actuator=self.actuator)
        broker.begin(5)
        broker.call("observe", {})
        return broker

    def test_rgb_depth_roundtrip_and_missing_effort_is_null(self):
        value = self.store.read()
        self.assertEqual(len(value["files"]), 4)
        self.assertIsNone(value["packet"]["robot"]["measured_efforts"])
        self.assertEqual([event[0] for event in self.audit.events], ["sensor_asset"] * 4 + ["sensor_packet"])
        rpc = self.store.rpc_observation()
        self.assertEqual(rpc["packet"]["observation_id"], "obs-1")
        self.assertEqual(self.store.depth_roi("fixed", [0, 0, 2, 2])["median"], 1.)

    def test_unknown_fields_and_scene_derived_calibration_rejected(self):
        for mutation in (lambda p: p.update(prim_path="/World/Vial"),
                         lambda p: p["robot"].update(object_pose=[0, 0, 0]),
                         lambda p: p["cameras"]["fixed"].update(instance_ids="labels.png"),
                         lambda p: p["calibration"].update(status="from_usd")):
            original = copy.deepcopy(self.packet)
            mutation(self.packet)
            self.write()
            with self.assertRaises(ValueError):
                self.store.read()
            self.packet = original

    def test_absolute_parent_and_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as external:
            outside = Path(external) / "secret.png"
            Image.fromarray(np.zeros((2, 2, 3), np.uint8)).save(outside)
            (self.root / "escape.png").symlink_to(outside)
            for path in (str(outside), "../secret.png", "escape.png"):
                self.packet["cameras"]["fixed"]["rgb"] = path
                self.write()
                with self.assertRaises(ValueError):
                    self.store.read()

    def test_nonfinite_depth_stays_unknown_and_is_not_zero_filled(self):
        np.save(self.root / "fixed.npy", np.array([[np.nan, np.inf], [0., -1.]], np.float32))
        result = self.store.depth_roi("fixed", [0, 0, 2, 2])
        self.assertEqual(result["valid_fraction"], 0.)
        self.assertIsNone(result["median"])
        self.assertIsNone(result["minimum"])
        self.assertIsNone(result["maximum"])

    def test_bad_depth_dtype_units_and_robot_nonfinite_rejected(self):
        np.save(self.root / "fixed.npy", np.array([["object"]] * 2, dtype=object))
        with self.assertRaises(ValueError):
            self.store.read()
        np.save(self.root / "fixed.npy", np.ones((2, 2), np.float32))
        for mutate in (lambda p: p["cameras"]["fixed"].update(depth_unit="mm"),
                       lambda p: p["robot"].update(effort_units=["Nm"] * 8),
                       lambda p: p["robot"]["joint_positions"].__setitem__(0, float("nan"))):
            original = copy.deepcopy(self.packet)
            mutate(self.packet)
            self.write()
            with self.assertRaises(ValueError):
                self.store.read()
            self.packet = original

    def test_timestamp_skew_and_boolean_timestamp_rejected(self):
        self.packet["cameras"]["wrist"]["timestamp_ns"] += 100_000_000
        self.write()
        with self.assertRaises(ValueError):
            self.store.read()
        self.packet["cameras"]["wrist"]["timestamp_ns"] = True
        self.write()
        with self.assertRaises(ValueError):
            self.store.read()

    def test_reused_observation_id_cannot_change_bytes_or_metadata(self):
        self.store.read()
        self.packet["robot"]["joint_positions"][0] = .1
        self.write()
        with self.assertRaises(ValueError):
            self.store.read()
        self.packet["robot"]["joint_positions"][0] = 0.
        self.write()
        Image.fromarray(np.full((2, 2, 3), 200, np.uint8)).save(self.root / "fixed.png")
        with self.assertRaises(ValueError):
            self.store.read()

    def test_id_replay_after_cache_eviction_is_rejected(self):
        original = copy.deepcopy(self.packet)
        for index in range(18):
            self.packet["observation_id"] = f"obs-{index}"
            self.packet["timestamp_ns"] += 1
            self.packet["robot"]["timestamp_ns"] += 1
            for camera in self.packet["cameras"].values():
                camera["timestamp_ns"] += 1
            self.write()
            self.store.read()
        self.packet = original
        self.packet["observation_id"] = "obs-0"
        self.write()
        with self.assertRaises(ValueError):
            self.store.read()

    def test_depth_disabled_cannot_be_retrieved_from_old_cache(self):
        self.store.read()
        self.store.switches["fixed"]["depth"] = False
        with self.assertRaises(ValueError):
            self.store.depth_roi("fixed", [0, 0, 2, 2], observation_id="obs-1")

    def test_audit_failure_prevents_sensor_exposure_and_actuation(self):
        self.audit.fail = True
        with self.assertRaises(OSError):
            self.store.read()
        self.assertEqual(self.store.cache, {})
        self.audit.fail = False
        broker = self.broker()
        self.audit.fail = True
        with self.assertRaises(OSError):
            broker.call("move_joints", {"positions": [0.] * 8, "duration_s": 1.})
        self.assertEqual(self.actuator.moves, [])
        self.assertTrue(self.actuator.stopped)
        self.assertTrue(broker.revoked)

    def test_valid_motion_audited_before_dispatch_and_stop_revokes(self):
        broker = self.broker()
        broker.call("move_joints", {"positions": [0.] * 8, "duration_s": 1.})
        self.assertEqual(len(self.actuator.moves), 1)
        broker.call("stop", {"reason": "test"})
        with self.assertRaises(RuntimeError):
            broker.call("gripper", {"opening_m": .01, "duration_s": 1.})
        self.assertEqual(len(self.actuator.moves), 1)

    def test_motion_limits_unknown_arguments_and_no_actuator(self):
        for positions, duration in (([100.] + [0.] * 7, 1.), ([.5] + [0.] * 7, .1),
                                    ([0.] * 8, float("nan")), ([0.] * 5, 1.)):
            broker = self.broker()
            with self.assertRaises(ValueError):
                broker.call("move_joints", {"positions": positions, "duration_s": duration})
            self.assertEqual(self.actuator.moves, [])
        broker = self.broker()
        with self.assertRaises(ValueError):
            broker.call("observe", {"prim_path": "/World/Vial"})
        broker = self.broker(actuator=False)
        with self.assertRaises(RuntimeError):
            broker.call("move_joints", {"positions": [0.] * 8, "duration_s": 1.})

    def test_stale_sensor_refuses_movement(self):
        broker = self.broker()
        self.store.cache["obs-1"]["received_monotonic_ns"] -= 3_000_000_000
        with self.assertRaises(RuntimeError):
            broker.call("move_joints", {"positions": [0.] * 8, "duration_s": 1.})
        self.assertEqual(self.actuator.moves, [])

    def test_queue_revocation_prevents_late_motion(self):
        queue = QueueActuator(self.root / "queue")
        lease = queue.begin(2.)
        queue.stop()
        with self.assertRaises(RuntimeError):
            queue.command("gripper", {"opening_m": .01, "duration_s": .1}, lease)
        self.assertEqual(list((queue.root / "commands").glob("*.json")), [])
        new_lease = queue.begin(2.)
        self.assertNotEqual(lease, new_lease)
        with self.assertRaises(RuntimeError):
            queue.command("gripper", {"opening_m": .01, "duration_s": .1}, lease)

    def test_queue_accepts_actual_adapter_rejection_codes_without_leaking_details(self):
        for code in ("lease_or_command_expired", "rejected", "adapter_closed"):
            with self.subTest(code=code):
                queue = QueueActuator(self.root / code)
                lease = queue.begin(2.)
                def respond():
                    deadline = time.monotonic() + 1
                    while time.monotonic() < deadline:
                        commands = list((queue.root / "commands").glob("*.json"))
                        if commands:
                            rid = commands[0].stem
                            atomic_json(queue.root / "replies" / commands[0].name,
                                        {"request_id":rid,"status":"failed","terminal":True,"error":code,"executed":False,"elapsed_sim_s":0.,"joint_positions":None,"joint_error":None,"arm_status":"pending","gripper_status":"unavailable","lease_valid":False})
                            return
                        time.sleep(.005)
                worker = threading.Thread(target=respond)
                worker.start()
                result=queue.command("gripper", {"opening_m": .01, "duration_s": .1}, lease)
                self.assertEqual(result["error"],code)
                self.assertTrue(result["terminal"])
                worker.join(timeout=1)
                self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()

"""Offline regression tests for ZRH v0.6.1 lossless simulation & recording speedups."""
from __future__ import annotations

from collections import Counter
from io import StringIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

WORK_ROOT = Path(__file__).resolve().parents[2]
for p in (WORK_ROOT / "ora-task-compat/robodojo_generic", WORK_ROOT / "ora-b601-pickup", WORK_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import backend_isaac
from cpu_affinity import discover_l3_domains, select_domain_cpus
from drive_diagnostics import DriveDiagnostics, _raw_contacts_interact


def test_raw_contacts_interact_uses_native_vector_getstate():
    calls = []

    class FakeFloat3:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def __getitem__(self, idx):
            raise AssertionError("per-component sequence indexing should not be called on FakeFloat3")

        def __getstate__(self):
            calls.append(1)
            return self._v

    pts = [
        SimpleNamespace(impulse=FakeFloat3(0.0, 0.0, 0.0), separation=0.010),
        SimpleNamespace(impulse=FakeFloat3(0.0, 0.25, 0.0), separation=0.010),
    ]
    assert _raw_contacts_interact(pts, 0, 2, native_vector=FakeFloat3) is True
    assert len(calls) == 2


def test_drive_diagnostics_compacts_zero_impulse_points_losslessly():
    diag = DriveDiagnostics.__new__(DriveDiagnostics)
    diag.session = SimpleNamespace(_clock=lambda: 42)
    diag.context = {"action_id": "act-1"}
    diag.task = "fill_egg_holder"
    diag.stream, diag.source_stream = StringIO(), StringIO()
    diag.totals = {"callback": Counter(), "current_step_buffer": Counter()}

    hdr = SimpleNamespace(
        actor0="/World/envs/env_0/rigid/egg/egg_0_1",
        actor1="/World/envs/env_0/geometry/egg_basket/egg_basket_0_5",
        collider0="/c0",
        collider1="/c1",
        contact_data_offset=0,
        num_contact_data=4,
        type="CONTACT_PERSIST",
    )
    pts = [
        SimpleNamespace(impulse=[0.0, 0.0, 0.0], separation=0.008, normal=[0, 0, 1], position=[1, 0, 0]),
        SimpleNamespace(impulse=[0.0, 0.0, 0.5], separation=0.0002, normal=[0, 0, 1], position=[2, 0, 0]),
        SimpleNamespace(impulse=[0.0, 0.0, 0.0], separation=0.0019, normal=[0, 0, 1], position=[3, 0, 0]),
        SimpleNamespace(impulse=[0.0, 0.0, 0.0], separation=-0.0001, normal=[0, 0, 1], position=[4, 0, 0]),
    ]
    diag._record_reports([hdr], pts, source_step=42)
    rows = [json.loads(line) for line in diag.source_stream.getvalue().splitlines()]
    assert len(rows) == 1
    contacts = rows[0]["contacts"]
    # Kept: idx 1 (nonzero imp), idx 2 (min positive zero-imp sep 0.0019), idx 3 (sep <= 0); idx 0 omitted
    assert len(contacts) == 3
    assert rows[0]["omitted_zero_impulse_points"] == 1
    assert sum(c["impulse"][2] for c in contacts) == 0.5
    assert min(c["separation_m"] for c in contacts) == -0.0001


def test_synchronize_motion_temporarily_bypasses_geometry_gate_and_restores_it(monkeypatch):
    seen_gates = []

    def fake_sync(*, manager, **kwargs):
        seen_gates.append(getattr(manager, "_robot_geometry_gate", None))
        return {
            "samples": [{"cameras": [{"simulation_time_s": 0.4}, {"simulation_time_s": 0.4}, {"simulation_time_s": 0.4}]}],
            "matched": True,
            "simulation_time_s": 0.4,
        }

    import ora.environment.backends.robodojo.camera_capture as cc

    monkeypatch.setattr(cc, "synchronize_render_products", fake_sync)
    monkeypatch.setattr(cc, "physical_camera_pose", lambda cam, use_fabric: None)
    sentinel_gate = lambda: {"passed": True}
    cm = SimpleNamespace(_robot_geometry_gate=sentinel_gate)
    env = SimpleNamespace(
        sim=SimpleNamespace(sim=SimpleNamespace(current_time_step_index=100, current_time=0.4)),
        capture_manager=cm,
        render=lambda: None,
        use_fabric=True,
        camera_manager=SimpleNamespace(cameras=[["c0", "c1", "c2"]]),
        harness_output_root=Path("/tmp"),
    )
    session = SimpleNamespace(environment=env)
    out = backend_isaac.synchronize_motion(session)
    assert seen_gates == [None]
    assert cm._robot_geometry_gate is sentinel_gate
    assert out["matched"] is True


def test_v061_ccd_domains(tmp_path: Path):
    for cpu, spec in [(0, "0-7,16-23"), (8, "8-15,24-31")]:
        d = tmp_path / f"cpu{cpu}/cache/index3"
        d.mkdir(parents=True)
        (d / "shared_cpu_list").write_text(spec + "\n")
    domains = discover_l3_domains(sysfs_root=tmp_path, allowed_cpus=set(range(32)))
    assert len(domains) == 2
    assert select_domain_cpus(domains, seat_index=3) == (1, domains[1])

"""Offline regression tests for ZRH v2.0.0 lossless simulation speedups and CCD affinity."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from zoetic.cpu_affinity import apply_from_env, discover_l3_domains, parse_cpu_list, select_domain_cpus
from zoetic.raw_contacts import native_header
from zoetic.sim_robodojo import SimRobodojoBackend
from zoetic.task_physics import TaskContacts


def test_native_header_compact_zero_impulse_preserves_sums_and_min_separation():
    pts = [
        SimpleNamespace(position=(1.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), separation=0.012),
        SimpleNamespace(position=(2.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.1, -0.2, 1.5), separation=0.0004),
        SimpleNamespace(position=(3.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), separation=0.0021),
        SimpleNamespace(position=(4.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), separation=-0.0002),
        SimpleNamespace(position=(5.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.5), separation=0.0001),
    ]
    hdr = SimpleNamespace(actor0=10, actor1=20, collider0=11, collider1=21, type="CONTACT_PERSIST",
                          contact_data_offset=0, num_contact_data=len(pts))
    full = native_header(hdr, pts, str, compact_zero_impulse=False)
    compact = native_header(hdr, pts, str, compact_zero_impulse=True)

    assert len(full["contacts"]) == 5
    # Kept: idx 1 (nonzero imp), idx 2 (min positive zero-imp sep 0.0021), idx 3 (sep <= 0), idx 4 (nonzero imp)
    assert len(compact["contacts"]) == 4
    assert compact["omitted_zero_impulse_points"] == 1

    full_imp = np.asarray([c["impulse"] for c in full["contacts"]], dtype=np.float64)
    comp_imp = np.asarray([c["impulse"] for c in compact["contacts"]], dtype=np.float64)
    assert np.array_equal(full_imp.sum(axis=0), comp_imp.sum(axis=0))
    assert math.isclose(
        float(np.linalg.norm(full_imp, axis=1).sum()),
        float(np.linalg.norm(comp_imp, axis=1).sum()),
        rel_tol=0.0,
        abs_tol=0.0,
    )
    assert min(c["separation"] for c in full["contacts"]) == min(c["separation"] for c in compact["contacts"])


def test_native_header_compact_all_zero_impulse_retains_closest_witness():
    pts = [
        SimpleNamespace(position=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), separation=0.009),
        SimpleNamespace(position=(1.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), separation=0.0018),
        SimpleNamespace(position=(2.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), impulse=(0.0, 0.0, 0.0), separation=0.005),
    ]
    hdr = SimpleNamespace(actor0=1, actor1=2, collider0=3, collider1=4, type="CONTACT_PERSIST",
                          contact_data_offset=0, num_contact_data=3)
    compact = native_header(hdr, pts, str, compact_zero_impulse=True)
    assert len(compact["contacts"]) == 1
    assert compact["contacts"][0]["separation"] == 0.0018
    assert compact["omitted_zero_impulse_points"] == 2


def test_clone_ctrl_val_is_independent_and_exact():
    orig = {"left_arm": {"position": [0.1, -0.2, 0.3]}, "meta": ("a", "b"), "arr": np.array([1.0, 2.0])}
    cloned = SimRobodojoBackend._clone_ctrl_val(orig)
    assert cloned["left_arm"]["position"] == [0.1, -0.2, 0.3]
    cloned["left_arm"]["position"][0] = 99.0
    cloned["arr"][0] = -5.0
    assert orig["left_arm"]["position"][0] == 0.1
    assert orig["arr"][0] == 1.0


def test_task_contacts_classify_cache_matches_uncached():
    tc = TaskContacts(
        "stack_blocks",
        {"block_0": "/World/envs/env_0/rigid/block/b0", "block_1": "/World/envs/env_0/rigid/block/b1", "block_2": "/World/envs/env_0/rigid/block/b2"},
        {"left": "/World/envs/env_0/robot0", "right": "/World/envs/env_0/robot1"},
    )
    samples = [
        "/World/envs/env_0/rigid/block/b0/mesh",
        "/World/envs/env_0/robot0/gripper_left",
        "/World/envs/env_0/robot1/link3",
        "/World/envs/env_0/Table/top",
        "/World/envs/env_0/room/wall",
    ]
    for p in samples * 3:
        assert tc._classify(p) == tc._classify_uncached(p)


def test_ccd_affinity_discovery_and_4seat_wrap(tmp_path: Path):
    for cpu, spec in [(0, "0-7,16-23"), (7, "0-7,16-23"), (8, "8-15,24-31"), (24, "8-15,24-31")]:
        d = tmp_path / f"cpu{cpu}/cache/index3"
        d.mkdir(parents=True)
        (d / "shared_cpu_list").write_text(spec + "\n")
    assert parse_cpu_list("0-3,16-17") == [0, 1, 2, 3, 16, 17]
    domains = discover_l3_domains(sysfs_root=tmp_path, allowed_cpus=set(range(32)))
    assert domains == [list(range(0, 8)) + list(range(16, 24)), list(range(8, 16)) + list(range(24, 32))]
    # Seats 0..3 wrap cleanly across the 2 CCDs (supporting 2-4 adaptive VRAM seats)
    assert select_domain_cpus(domains, seat_index=0) == (0, domains[0])
    assert select_domain_cpus(domains, seat_index=1) == (1, domains[1])
    assert select_domain_cpus(domains, seat_index=2) == (0, domains[0])
    assert select_domain_cpus(domains, seat_index=3) == (1, domains[1])
    res = apply_from_env({}, sysfs_root=tmp_path)
    assert res["applied"] is False and res["selected_domain"] is None

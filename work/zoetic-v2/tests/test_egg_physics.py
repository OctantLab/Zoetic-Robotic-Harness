import numpy as np
from zoetic.egg_physics import FINGERS, _new_egg, _observed_carry, _pair_loads


def test_carry_needs_both_measured_fingers_and_contiguous_motion():
    state, starts = _new_egg(), {}
    left, right = FINGERS[:2]
    limits = {left: 0.0, right: 0.0}
    load = {left: ([1, 0, 0], 1, None), right: ([-1, 0, 0], 1, None)}

    def sample(step, z, x=0.01, loads=load, thresholds=limits):
        positions = {"egg": [0, 0, z], left: [-x, 0, z], right: [x, 0, z]}
        _observed_carry(state, starts, step, positions, loads, 0.01, thresholds)

    for step in range(26):
        sample(step, step * 0.001, thresholds={left: 0.0})
    assert state["lift_carry"] is None
    for step in range(26, 44):
        sample(step, step * 0.001)
    for step in range(45, 70):
        sample(step, step * 0.001)
    assert state["lift_carry"] is None
    sample(70, 0.07)
    assert state["lift_carry"]["first_step"] == 45
    sample(71, 0.071, x=0.013, loads={})
    assert state["release"]["step"] == 71 and state["withdrawal"] is None
    poses = {"egg": [0, 0, 0.071], left: [-0.02, 0, 0.1], right: [0.02, 0, 0.1]}
    _observed_carry(state, starts, 72, poses, {}, 0.02, limits)
    assert state["withdrawal"]["step"] == 72


def test_named_pair_vertical_impulse_tracks_actor_order_and_cancelling_points():
    paths = {"/shell": "target0", "/base": "tray"}
    rec = {
        "headers": [
            {
                "paths": {"actor0": "/base", "actor1": "/shell"},
                "contacts": [
                    {"impulse": [1.0, 0.0, -0.003], "separation": 0.002},
                    {"impulse": [-1.0, 0.0, -0.002], "separation": 0.001},
                ],
            }
        ]
    }
    vec, point_sum, sep = _pair_loads(rec, paths)["target0"]["tray"]
    assert np.allclose(vec, [0, 0, 0.005])
    assert point_sum > 2 and sep == 0.001


def test_four_socket_terminal_proof_distinguishes_placement_from_carry(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import json

    import trimesh
    from zoetic import raw_contacts
    from zoetic.egg_physics import EGGS, REST, evaluate_archive

    root = tmp_path / "private-egg-audit"
    root.mkdir()
    mesh = trimesh.creation.icosphere(subdivisions=0, radius=4).triangles
    digest = hashlib.sha256(mesh.tobytes()).hexdigest()
    np.save(root / "shell.npy", mesh)
    coords = [(-20, -20), (20, -20), (-20, 20), (20, 20)]
    actors = {key: "/" + key for key in (*EGGS, *FINGERS, "tray", "lid", "basket")}
    names = {"file": "shell.npy", "triangle_sha256": digest, "units": "mm"}
    meta = {
        "actors": actors,
        "visible_geometry": {key: names for key in EGGS},
        "noise_ceilings_Ns": dict.fromkeys(FINGERS, 0.0),
        "aperture_z_mm": 0.0,
        "apertures_mm": [[[x + a, y + b] for a, b in ((-8, -8), (8, -8), (8, 8), (-8, 8))] for x, y in coords],
    }
    (root / "metadata.json").write_text(json.dumps(meta))
    poses = {key: [x / 1000, y / 1000, 0, 0, 0, 0, 1] for key, (x, y) in zip(EGGS, coords)}
    poses["tray"] = [0, 0, 0, 0, 0, 0, 1]
    with gzip.open(root / "poses.jsonl.gz", "wt") as stream:
        for step in range(1, REST + 1):
            stream.write(
                json.dumps({"step": step, "phase": 1, "source_step": step, "poses": poses, "lid_ratio": 1.0})
                + "\n"
            )
    headers = [
        {
            "paths": {"actor0": actors[egg], "actor1": "/tray"},
            "contacts": [{"impulse": [0, 0, 0.01], "separation": 0.0}],
        }
        for egg in EGGS
    ]
    reports = [
        {
            "channel": "direct",
            "available": True,
            "read_step": s,
            "source_step": s,
            "action_phase": 1,
            "headers": headers,
        }
        for s in range(1, REST + 1)
    ]
    monkeypatch.setattr(raw_contacts, "iter_records", lambda path: iter(reports))
    result = evaluate_archive(root)
    assert result["distinct_sockets"] and result["lid_closed"]
    assert all(
        e["supported_stable"] is True and e["upward_support_steps"] == 250 for e in result["eggs"].values()
    )
    assert result["passed"] is None and all(e["stable"] is None for e in result["eggs"].values())
    reports[-1]["available"] = False
    result = evaluate_archive(root)
    assert all(
        e["upward_support_steps"] is None and e["supported_stable"] is None for e in result["eggs"].values()
    )

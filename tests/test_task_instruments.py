import hashlib
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from zoetic import task_instruments as instruments


def test_live_travel_bounds_and_missing(monkeypatch):
    joint = {"position": .012, "lower": -.001, "upper": .013}
    obj = NS(get_joint_info=lambda joint_name: joint)
    manager = NS(
        get_instance_name=lambda env_idx, label: label,
        get_instance_metadata=lambda env_idx, inst_name: {"passive": {"functional": {"press": {
            "parent_joint": "spring" if inst_name != "button1" else []}}}},
        get_scene_object=lambda env_idx, inst_name: obj,
    )
    buttons = instruments.ButtonTravel(manager)
    assert buttons.sample()["button0"] == {"joint": "spring", "position_m": .012, "lower_m": -.001, "upper_m": .013}
    assert "missing" in buttons.sample()["button1"]
    joint["position"] = .0005
    assert buttons.columns()[0] == .0005
    assert np.isnan(buttons.columns()[3:6]).all()
    joint["upper"] = -.001
    assert np.isnan(buttons.columns()).all()


def test_first_scene_binding_with_applied_layer_and_missing_sensor(tmp_path, monkeypatch):
    source = tmp_path / "object.usdz"
    loaded = tmp_path / "patched.usdc"
    source.write_bytes(b"source")
    loaded.write_bytes(b"loaded")
    source.with_name("metadata.json").write_text("{}")
    record = dict(label="basket0", prim_path="/World/envs/env_0/b", category="basket", category_idx=2,
                  inst_name="basket2_0", usd_path=str(source), scale=[1, 1, 1])
    obj = NS(usd_path=str(loaded))
    group = NS(layout_records_by_env=[[record]])
    manager = NS(object_records_by_type={"Geometry": group},
                 get_scene_object=lambda env_idx, inst_name: obj, table_info=[{"height": .765}],
                 get_instance_pose=lambda **kw: ([.2, .3, .4], [1, 0, 0, 0]))
    env = NS(scene_manager=NS(env_origins=[[1, 2, 3]], layout_manager=manager))
    monkeypatch.setattr(instruments, "stage_actors", lambda stage, path: {"rigid_bodies": [], "colliders": [path]})
    coords_mm = np.array([[[0, 0, 0], [1000, 0, 0], [0, 500, 0]]]).astype(float)
    instruments.capture_scene(tmp_path, env, "classify_objects", lambda: 101, None,
                              lambda *_: coords_mm, lambda *_: [1.2, 2.3, 3.4, 0, 0, 0, 1], {})
    out = tmp_path / "private-task-instruments"
    scene = json.loads((out / "scene.json").read_text())
    assert (scene["physics_step"], scene["same_step"], scene["first_observation"]) == (101, True, None)
    row = scene["objects"]["basket0"]
    assert row["orientation_wxyz"] == [1, 0, 0, 0] and row["position_m"] == [.2, .3, .4]
    assert row["fixed_world_pose"]["position_m"] == [1.2, 2.3, 3.4]
    assert row["loaded_usd"]["sha256"] == hashlib.sha256(b"loaded").hexdigest()
    assert row["source_usd"]["sha256"] == hashlib.sha256(b"source").hexdigest()
    with np.load(out / row["mesh"]["file"], allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["vertices"][archive["faces"]], coords_mm / 1000)
    directory = tmp_path / "public/observations/obs-1"
    directory.mkdir(parents=True)
    packet = {"cameras": {"head": {}, "left_wrist": {}, "right_wrist": {}}}
    (directory / "packet.json").write_text(json.dumps(packet))
    instruments.bind_observation(tmp_path, 102, "obs-1", packet)
    link = json.loads((out / "scene.json").read_text())["first_observation"]
    assert link["matches_scene_step"] is False
    assert json.loads((directory / "packet.json").read_text()) == packet
    instruments.bind_observation(tmp_path, 101, "obs-1", packet)
    assert json.loads((out / "scene.json").read_text())["first_observation"]["matches_scene_step"] is True


def test_missing_or_nonfinite_pose_fails_measurement():
    with pytest.raises(ValueError):
        instruments.vector([np.nan, 0, 0], 3)

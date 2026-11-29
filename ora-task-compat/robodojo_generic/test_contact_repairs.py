"""The repair must follow the actual layout on reset and leave unrelated scenes alone."""
from types import SimpleNamespace

import pytest

import contact_repairs


def test_control_tasks_and_other_robots_keep_the_original_scene_factory():
    cfg = {"task": "deposit_coin", "layout_id": 33, "robot": "b601", "physics_device": "cpu"}
    for task, layout in (("deposit_coin", 33), ("plug_in_charger", 41), ("arrange_largest_number", 28)):
        assert contact_repairs.for_config(dict(cfg, task=task, layout_id=layout)) is None
    for options in ({"robot": "arx_x5"}, {"physics_device": "cuda:0"}):
        assert contact_repairs.for_config(dict(cfg, task="arrange_largest_number", layout_id=29, **options)) is None


def test_layout_relaunch_and_repeated_digit_creation(tmp_path, monkeypatch):
    calls = []

    def layer(source, directory, name, mass):
        assert mass == .1
        calls.append(source)
        return str(directory / (name + ".usda")), {"source": source}

    monkeypatch.setattr(contact_repairs, "_digit_layer", layer)
    wrap = contact_repairs.for_config(dict(task="arrange_largest_number", layout_id=29, robot="b601",
                                          physics_device="cpu", output_root=str(tmp_path)))

    class Base:
        def _post_setup_scene(self, sim):
            pass

    env = wrap(Base)()
    root = "/World"
    manager = SimpleNamespace(
        create_scene_object=lambda env_id, asset, *args: asset,
        reload_env_scene=lambda env_id: None,
        layout_manager=SimpleNamespace(env_roots=[root]), num_envs=1,
        config={"env0": {"Rigid": {"number": []}}},
    )
    env.scene_manager = manager

    def spawn(name):
        return env.scene_manager.create_scene_object(0, "original.usd", "/World/rigid/number/" + name,
                                                     {"physics": {"mass": .1}}, None, None, None)

    env.harness_loaded_layout_id = 29
    env._post_setup_scene(None)
    declared = manager.config["env0"]["Rigid"]["number"]
    declared.append({"inst_name": "number_13_3", "prim_path": root + "/rigid/number/number_13_3"})
    assert env.expected_contact_records == 1 and not env.contact_corrections
    assert spawn("number_13_3").endswith("number_13_3.usda")
    assert spawn("number_13_3").endswith("number_13_3.usda")
    assert spawn("number_13_2") == "original.usd"
    assert calls == ["original.usd"]
    assert len(env.contact_corrections) == env.expected_contact_records == 1
    manager.reload_env_scene(0)
    assert env.expected_contact_records == 1 and not env.contact_corrections
    for name in ("number_20_3", "number_23_3"):
        declared[:] = [{"inst_name": name, "prim_path": root + "/rigid/number/" + name}]
        manager.reload_env_scene(0)
        assert spawn(name) == "original.usd"
        assert env.expected_contact_records == 0 and not env.contact_corrections
    env.contact_corrections["/World/rigid/number/number_13_3"] = {}
    with pytest.raises(RuntimeError, match="Unexpected digit contact corrections"):
        _ = env.expected_contact_records
    manager.reload_env_scene(0)
    env.harness_loaded_layout_id = 30
    env._post_setup_scene(None)
    assert spawn("number_13_3") == "original.usd"
    assert not env.contact_corrections


def test_four_eggs_share_one_local_asset_and_keep_the_layout_mass(tmp_path, monkeypatch):
    import egg_contact_physics
    writes = []
    def prepare(source, layer, mass, **options):
        writes.append((source, mass, options))
        return {"source": source}
    monkeypatch.setattr(egg_contact_physics, "write_asset_layer", prepare)
    env = SimpleNamespace(harness_loaded_layout_id=26, contact_corrections={},
                          scene_manager=SimpleNamespace(create_scene_object=lambda i, asset, *args: asset))
    contact_repairs._bind_asset_creation(env, "fill_egg_holder", (26,), tmp_path, {})
    def spawn(path, **options):
        return env.scene_manager.create_scene_object(0, "original.usd", path, {"physics": {"mass": .3, **options}},
                                                     None, None, None)
    for i in range(1, 5):
        assert spawn(f"/World/rigid/egg/egg_0_{i}").endswith("egg-0.usdc")
    assert spawn("/World/articulation/egg_holder/egg_holder_0_7") == "original.usd"
    assert len(env.contact_corrections) == 4
    assert writes == [("original.usd", .3, {"refine_shell": True, "match_mass": True, "material": (.6, 1.5, 0.)})]
    assert spawn("/World/rigid/egg/egg_0_1", dynamic_friction=.7).endswith("egg-1.usdc")
    assert writes[-1][2]["material"] == (.6, .7, 0.)


def test_egg_articulations_are_patched_only_in_layout_26_after_scene_creation(tmp_path, monkeypatch):
    import sys

    stage = object()
    calls = []
    usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(usd=usd))
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    tray = SimpleNamespace(apply=lambda s, p: calls.append(("holder", s, p)) or [p])
    fingers = SimpleNamespace(apply=lambda s: calls.append(("fingers", s)) or ["four fingers"])
    monkeypatch.setitem(sys.modules, "egg_tray_contact", tray)
    monkeypatch.setitem(sys.modules, "egg_finger_contact", fingers)

    class Base:
        def _post_setup_scene(self, sim):
            calls.append(("scene", self.harness_loaded_layout_id))

    wrap = contact_repairs.for_config(dict(task="fill_egg_holder", robot="b601", physics_device="cpu",
                                           layout_id=26, layout_schedule=[26, 27], output_root=str(tmp_path)))
    env = wrap(Base)()
    env.scene_manager = SimpleNamespace(create_scene_object=lambda *args: None)
    env.harness_loaded_layout_id = 26
    env._post_setup_scene(None)
    assert [entry[0] for entry in calls] == ["scene", "holder", "fingers"]
    assert calls[1][1] is stage and calls[2][1] is stage
    assert set(env.contact_corrections) == {"holder", "fingers"}
    assert env.expected_contact_records == 6
    env.harness_loaded_layout_id = 27
    env._post_setup_scene(None)
    assert calls[-1] == ("scene", 27)
    assert not env.contact_corrections and env.expected_contact_records == 0


def test_sweep_uses_correct_pan_on_each_spawn_and_only_selected_layouts(tmp_path, monkeypatch):
    import sys
    import sweep_contact_physics

    cfg = dict(task="sweep_blocks", layout_id=27, robot="b601", physics_device="cpu",
               output_root=str(tmp_path))
    for change in ({"layout_id": 5}, {"robot": "arx_x5"}, {"physics_device": "cuda:0"}):
        assert contact_repairs.for_config(dict(cfg, **change)) is None
    usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: "stage"))
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(usd=usd))
    monkeypatch.setitem(sys.modules, "omni.usd", usd)
    layers = []
    monkeypatch.setattr(sweep_contact_physics, "apply_robot", lambda stage: [stage, "right fingers"])
    def write(source, path, mass):
        layers.append((source, mass))
        return {"layer": str(path)}
    monkeypatch.setattr(sweep_contact_physics, "write_pan_layer", write)

    class Base:
        def _post_setup_scene(self, sim):
            pass
    env = contact_repairs.for_config(dict(cfg, layout_schedule=[27, 5, 4]))(Base)()
    env.scene_manager = SimpleNamespace(create_scene_object=lambda i, asset, *args: asset)
    def spawn(kind):
        path = f"/World/rigid/{kind}/{kind}_0_1"
        return env.scene_manager.create_scene_object(0, kind+".usd", path, {"physics":{"mass": .15}},
                                                     None, None, None)
    for layout in (27, 27, 5, 4):
        env.harness_loaded_layout_id = layout
        env._post_setup_scene(None)
        assert spawn("broom") == "broom.usd"
        assert spawn("small_cube") == "small_cube.usd"
        pan = spawn("broom_shovel")
        if layout == 5:
            assert pan == "broom_shovel.usd"
            assert not env.contact_corrections and env.expected_contact_records == 0
        else:
            assert pan.endswith("/dustpan-0.usdc")
            assert len(env.contact_corrections) == env.expected_contact_records == 2
    assert layers == [("broom_shovel.usd", .15)]


def test_every_run_of_a_task_with_a_repair_entry_says_whether_it_was_repaired():
    base = {"robot": "b601", "physics_device": "cpu", "eval_seed": 0}
    assert contact_repairs.reset_record(dict(base, task="deposit_coin", layout_id=33), 33, 0, {}) is None
    done = contact_repairs.reset_record(dict(base, task="sweep_blocks", layout_id=27), 27, 2, {"fingers": {}, "pan": {}})
    assert done["applied"] is True and done["note"] == "applied" and done["expected_records"] == 2 and done["eval_seed"] == 0
    other = contact_repairs.reset_record(dict(base, task="sweep_blocks", layout_id=5), 5, 0, {})
    assert other["applied"] is False and "not in the repair table" in other["note"] and other["corrections"] == {}
    gpu = contact_repairs.reset_record(dict(base, task="arrange_largest_number", layout_id=29, physics_device="cuda:0"), 29, 0, {})
    assert gpu["applied"] is False and gpu["note"] == "contact repairs are only defined for CPU physics"
    # Evaluation seeds 1 and 2 of layout 29 hold no digit instance number_13_3: selected, nothing repaired, and it says so.
    empty = contact_repairs.reset_record(dict(base, task="arrange_largest_number", layout_id=29, eval_seed=1), 29, 0, {})
    assert empty["applied"] is False and empty["selection"]["selected"] is True and "nothing this repair targets" in empty["note"]


def test_xylophone_selection_is_by_seed_and_layout_and_a_missing_robot_key_means_b601():
    cfg = {"task": "play_Xylophone", "physics_device": "cpu"}
    assert contact_repairs.status(dict(cfg, eval_seed=1, layout_id=10))["selected"] is True
    assert contact_repairs.status(dict(cfg, eval_seed=0, layout_id=10))["selected"] is False
    assert contact_repairs.status(dict(cfg, eval_seed=1, layout_id=10, robot="arx_x5"))["reason"] == "contact repairs are only defined for the B601"
    egg = contact_repairs.status({"task": "fill_egg_holder", "physics_device": "cpu", "eval_seed": 2, "layout_id": 43})
    assert egg["selected"] is True and egg["layouts_with_repair"] == [26, 43]
    assert contact_repairs.status({"task": "press_by_number", "physics_device": "cpu", "layout_id": 64})["layouts_with_repair"] == "0..64"

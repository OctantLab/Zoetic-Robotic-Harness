"""Contact repairs are selected by the assets in the loaded scene (v0.5.1), not by layout number."""
import hashlib
import sys
from types import SimpleNamespace

import pytest

import contact_repairs
import xylophone_contact_physics


def asset(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    return str(path), hashlib.sha256(content).hexdigest()


class Base:
    def _post_setup_scene(self, sim):
        pass


def omni(monkeypatch, stage="stage"):
    usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(usd=usd))
    monkeypatch.setitem(sys.modules, "omni.usd", usd)


def test_only_task_robot_and_physics_device_decide_whether_the_repair_code_is_installed(tmp_path):
    cfg = {"robot": "b601", "physics_device": "cpu", "output_root": str(tmp_path)}
    for task, layout in (("deposit_coin", 33), ("plug_in_charger", 41)):
        assert contact_repairs.for_config(dict(cfg, task=task, layout_id=layout)) is None
    for options in ({"robot": "arx_x5"}, {"physics_device": "cuda:0"}):
        assert contact_repairs.for_config(dict(cfg, task="arrange_largest_number", layout_id=29, **options)) is None
        assert contact_repairs.for_config(dict(cfg, task="play_Xylophone", layout_id=10, eval_seed=1, **options)) is None
    gpu_eggs = dict(cfg, task="fill_egg_holder", layout_id=26, physics_device="cuda:0")
    assert contact_repairs.for_config(gpu_eggs) is not None
    record = contact_repairs.reset_record(gpu_eggs, 26, 6, {"fingers": []})
    assert record["applied"] and not record["tested_on_this_eval_seed_and_layout"]
    assert "CPU is the reference" in record["scientific_device_comparison"]
    # v0.5.0 returned None for layouts outside its table; the layout number no longer decides.
    for task, layout in (("arrange_largest_number", 28), ("sweep_blocks", 5), ("fill_egg_holder", 3), ("insert_tubes", 54),
                         ("press_by_number", 0)):
        assert contact_repairs.for_config(dict(cfg, task=task, layout_id=layout)) is not None
    # v0.5.3: the xylophone repair is again limited to its tested (evaluation seed, layout) pairs
    assert contact_repairs.for_config(dict(cfg, task="play_Xylophone", layout_id=3)) is None
    assert contact_repairs.for_config(dict(cfg, task="play_Xylophone", layout_id=5, eval_seed=0)) is None
    assert contact_repairs.for_config(dict(cfg, task="play_Xylophone", layout_id=11, eval_seed=0)) is not None
    assert contact_repairs.for_config(dict(cfg, task="play_Xylophone", layout_id=10, eval_seed=1)) is not None


def test_a_rigid_object_is_a_target_by_model_file_and_scale_only(tmp_path, monkeypatch):
    three, sha = asset(tmp_path, "three.usdz", b"digit three")
    other, _ = asset(tmp_path, "other.usdz", b"another file")
    monkeypatch.setitem(contact_repairs.RIGID_ASSETS, "arrange_largest_number", {("rigid", "number"): {13: sha}})
    target = contact_repairs.rigid_target
    assert target("arrange_largest_number", "/World/envs/env_0/rigid/number/number_13_3", three, (1, 1, 1))
    assert target("arrange_largest_number", "/World/envs/env_0/rigid/number/number_13_1", three, None)
    assert not target("arrange_largest_number", "/World/envs/env_0/rigid/number/number_20_3", three, (1, 1, 1))     # other model
    assert not target("arrange_largest_number", "/World/envs/env_0/rigid/number/number_13_3", other, (1, 1, 1))     # other file
    assert not target("arrange_largest_number", "/World/envs/env_0/rigid/number/number_13_3", three, (1, 1, 2))     # scaled
    assert not target("arrange_largest_number", "/World/envs/env_0/rigid/number/number_13_3", str(tmp_path / "gone"), None)
    assert not target("arrange_largest_number", "/World/envs/env_0/geometry/number/number_13_3", three, None)       # other group
    assert not target("sweep_blocks", "/World/envs/env_0/rigid/number/number_13_3", three, None)


def test_digit_three_is_repaired_on_any_layout_that_holds_it_and_other_digits_are_left(tmp_path, monkeypatch):
    three, sha = asset(tmp_path, "three.usdz", b"digit three")
    other, _ = asset(tmp_path, "other.usdz", b"another digit")
    monkeypatch.setitem(contact_repairs.RIGID_ASSETS, "arrange_largest_number", {("rigid", "number"): {13: sha}})
    calls = []

    def layer(source, directory, name, mass):
        assert mass == .1
        calls.append(source)
        return str(directory / (name + ".usda")), {"source": source}

    monkeypatch.setattr(contact_repairs, "_digit_layer", layer)
    wrap = contact_repairs.for_config(dict(task="arrange_largest_number", layout_id=7, robot="b601",
                                           physics_device="cpu", output_root=str(tmp_path)))
    env = wrap(Base)()
    root = "/World"
    manager = SimpleNamespace(
        create_scene_object=lambda env_id, source, *args: source,
        reload_env_scene=lambda env_id: None,
        layout_manager=SimpleNamespace(env_roots=[root]), num_envs=1,
        config={"env0": {"Rigid": {"number": []}}},
    )
    env.scene_manager = manager

    def declare(name, source):
        return {"inst_name": name, "prim_path": f"{root}/rigid/number/{name}", "usd_path": source, "scale": [1., 1., 1.]}

    def spawn(name, source):
        return env.scene_manager.create_scene_object(0, source, f"{root}/rigid/number/{name}",
                                                     {"physics": {"mass": .1}}, None, None, (1., 1., 1.))

    env.harness_loaded_layout_id = 7                      # not a tested layout: the asset decides
    env._post_setup_scene(None)
    declared = manager.config["env0"]["Rigid"]["number"]
    declared[:] = [declare("number_13_2", three), declare("number_20_1", other)]
    assert env.expected_contact_records == 1 and not env.contact_corrections
    assert spawn("number_13_2", three).endswith("number_13_2.usda")
    assert spawn("number_13_2", three).endswith("number_13_2.usda")
    assert spawn("number_20_1", other) == other
    assert calls == [three]
    assert len(env.contact_corrections) == env.expected_contact_records == 1
    manager.reload_env_scene(0)
    assert env.expected_contact_records == 1 and not env.contact_corrections
    # A layout without the digit 3 asset: nothing is repaired, and the count that is checked says so.
    declared[:] = [declare("number_20_3", other), declare("number_13_4", other)]
    manager.reload_env_scene(0)
    assert spawn("number_20_3", other) == other and spawn("number_13_4", other) == other
    assert env.expected_contact_records == 0 and not env.contact_corrections
    env.contact_corrections[f"{root}/rigid/number/number_13_9"] = {}
    with pytest.raises(RuntimeError, match="Unexpected contact corrections"):
        _ = env.expected_contact_records


def test_four_eggs_share_one_local_asset_and_keep_the_layout_mass(tmp_path, monkeypatch):
    import egg_contact_physics
    egg, sha = asset(tmp_path, "egg.usdz", b"egg")
    monkeypatch.setitem(contact_repairs.RIGID_ASSETS, "fill_egg_holder", {("rigid", "egg"): {0: sha}})
    writes = []

    def prepare(source, layer, mass, **options):
        writes.append((source, mass, options))
        return {"source": source}

    monkeypatch.setattr(egg_contact_physics, "write_asset_layer", prepare)
    env = SimpleNamespace(harness_loaded_layout_id=26, contact_corrections={},
                          scene_manager=SimpleNamespace(create_scene_object=lambda i, source, *args: source))
    contact_repairs._bind_asset_creation(env, "fill_egg_holder", tmp_path, {})

    def spawn(path, **options):
        return env.scene_manager.create_scene_object(0, egg, path, {"physics": {"mass": .3, **options}},
                                                     None, None, (1., 1., 1.))

    for i in range(1, 5):
        assert spawn(f"/World/rigid/egg/egg_0_{i}").endswith("egg-0.usdc")
    assert spawn("/World/articulation/egg_holder/egg_holder_0_7") == egg
    assert len(env.contact_corrections) == 4
    assert writes == [(egg, .3, {"refine_shell": True, "match_mass": True, "material": (.6, 1.5, 0.)})]
    assert spawn("/World/rigid/egg/egg_0_1", dynamic_friction=.7).endswith("egg-1.usdc")
    assert writes[-1][2]["material"] == (.6, .7, 0.)


def test_egg_scene_is_repaired_where_the_checked_eggs_and_holder_are_and_left_alone_elsewhere(tmp_path, monkeypatch):
    egg, sha = asset(tmp_path, "egg.usdz", b"egg")
    monkeypatch.setitem(contact_repairs.RIGID_ASSETS, "fill_egg_holder", {("rigid", "egg"): {0: sha}})
    omni(monkeypatch, stage := object())
    calls = []
    monkeypatch.setitem(sys.modules, "egg_tray_contact", SimpleNamespace(apply=lambda s, p: calls.append(("holder", s, p)) or [p]))
    monkeypatch.setitem(sys.modules, "egg_finger_contact", SimpleNamespace(apply=lambda s: calls.append(("fingers", s)) or ["four"]))
    verdict = {}

    def holder(instance):
        if verdict["fail"]:
            raise ValueError("Unverified egg or holder source fingerprint")
        return "/World/envs/env_0/articulation/egg_holder/egg_holder_0_3"

    monkeypatch.setattr(contact_repairs, "_cross_layout_egg_holder", holder)
    eggs = [{"prim_path": f"/World/envs/env_0/rigid/egg/egg_0_{i}", "usd_path": egg, "scale": [1., 1., 1.]} for i in range(1, 5)]
    wrap = contact_repairs.for_config(dict(task="fill_egg_holder", robot="b601", physics_device="cpu",
                                           layout_id=26, layout_schedule=[26, 27], output_root=str(tmp_path)))
    env = wrap(Base)()
    env.scene_manager = SimpleNamespace(create_scene_object=lambda *args: None, num_envs=1, config={"env0": {"Rigid": {"egg": eggs}}})
    env.harness_loaded_layout_id = 26
    env._post_setup_scene(None)
    assert calls == [("holder", stage, contact_repairs.EGG_HOLDER_LAYOUT_26), ("fingers", stage)]
    assert set(env.contact_corrections) == {"holder", "fingers"} and env.expected_contact_records == 6
    # Another layout with the same checked assets: repaired, with the holder path of that layout.
    calls.clear(); verdict["fail"] = False
    env.harness_loaded_layout_id = 27
    env._post_setup_scene(None)
    assert calls[0] == ("holder", stage, "/World/envs/env_0/articulation/egg_holder/egg_holder_0_3")
    assert env.expected_contact_records == 6 and env.contact_repair_detail is None
    # A layout whose eggs or holder are not the checked ones: nothing is changed and the reason is kept.
    calls.clear(); verdict["fail"] = True
    env.harness_loaded_layout_id = 28
    env._post_setup_scene(None)
    assert calls == [] and not env.contact_corrections and env.expected_contact_records == 0
    assert "Unverified egg or holder source fingerprint" in env.contact_repair_detail


def test_dustpan_is_repaired_by_asset_on_every_layout_and_another_pan_is_left(tmp_path, monkeypatch):
    import sweep_contact_physics
    pan, sha = asset(tmp_path, "pan.usdz", b"dustpan")
    strange, _ = asset(tmp_path, "strange.usdz", b"another dustpan")
    monkeypatch.setitem(contact_repairs.RIGID_ASSETS, "sweep_blocks", {("rigid", "broom_shovel"): {0: sha}})
    omni(monkeypatch)
    layers = []
    monkeypatch.setattr(sweep_contact_physics, "apply_robot", lambda stage: [stage, "right fingers"])

    def write(source, path, mass):
        layers.append((source, mass))
        return {"layer": str(path)}

    monkeypatch.setattr(sweep_contact_physics, "write_pan_layer", write)
    cfg = dict(task="sweep_blocks", layout_id=27, robot="b601", physics_device="cpu", output_root=str(tmp_path))
    env = contact_repairs.for_config(dict(cfg, layout_schedule=[27, 5, 4]))(Base)()
    declared = []
    env.scene_manager = SimpleNamespace(create_scene_object=lambda i, source, *args: source, num_envs=1,
                                        config={"env0": {"Rigid": {"broom_shovel": declared}}})

    def spawn(kind, source):
        path = f"/World/rigid/{kind}/{kind}_0_1"
        return env.scene_manager.create_scene_object(0, source, path, {"physics": {"mass": .15}}, None, None, (1., 1., 1.))

    for layout, source in ((27, pan), (27, pan), (5, pan), (4, pan), (9, strange)):
        declared[:] = [{"prim_path": "/World/rigid/broom_shovel/broom_shovel_0_1", "usd_path": source, "scale": [1., 1., 1.]}]
        env.harness_loaded_layout_id = layout
        env._post_setup_scene(None)
        assert spawn("broom", pan) == pan and spawn("small_cube", pan) == pan
        made = spawn("broom_shovel", source)
        if source is strange:
            assert made == strange and not env.contact_corrections and env.expected_contact_records == 0
        else:                                             # layout 5 was skipped by the v0.5.0 table
            assert made.endswith("/dustpan-0.usdc")
            assert len(env.contact_corrections) == env.expected_contact_records == 2
    assert layers == [(pan, .15)]


def test_buttons_are_checked_by_model_file_and_scale(tmp_path, monkeypatch):
    two, sha2 = asset(tmp_path, "two.usdz", b"button two")
    three, sha3 = asset(tmp_path, "three.usdz", b"button three")
    monkeypatch.setattr(contact_repairs, "BUTTON_ASSETS", {2: sha2, 3: sha3})
    omni(monkeypatch)
    monkeypatch.setitem(sys.modules, "button_press_physics", SimpleNamespace(apply=lambda stage: ["ten shapes"]))

    def scene(*models, scale=(1., 1., 1.)):
        files = {2: two, 3: three}
        return {"env0": {"Articulation": {"SpringButton": [{"category_idx": m, "usd_path": files.get(m, two), "scale": list(scale)}
                                                           for m in models]}}}

    env = contact_repairs.for_config(dict(task="press_by_number", layout_id=40, robot="b601", physics_device="cpu",
                                          output_root=str(tmp_path)))(Base)()
    for layout, config, repaired in ((40, scene(2, 3, 2), True), (41, scene(2, 2, 2), False), (42, scene(2, 3, 2, scale=(1, 1, 2)), False)):
        env.scene_manager = SimpleNamespace(config=config)
        env.harness_loaded_layout_id = layout
        env._post_setup_scene(None)
        assert bool(env.contact_corrections) is repaired and env.expected_contact_records == (1 if repaired else 0)
        assert (env.contact_repair_detail is None) is repaired


def test_every_reset_of_a_task_with_a_repair_says_what_happened_and_whether_the_layout_was_tested():
    base = {"robot": "b601", "physics_device": "cpu", "eval_seed": 0}
    assert contact_repairs.reset_record(dict(base, task="deposit_coin", layout_id=33), 33, 0, {}) is None
    done = contact_repairs.reset_record(dict(base, task="sweep_blocks", layout_id=27), 27, 2, {"fingers": {}, "pan": {}})
    assert done["applied"] is True and done["note"] == "applied" and done["tested_on_this_eval_seed_and_layout"] is True
    new = contact_repairs.reset_record(dict(base, task="sweep_blocks", layout_id=5), 5, 2, {"fingers": {}, "pan": {}})
    assert new["applied"] is True and new["tested_on_this_eval_seed_and_layout"] is False
    assert new["note"] == "applied; the repair was not tested on this evaluation seed and layout"
    gpu = contact_repairs.reset_record(dict(base, task="arrange_largest_number", layout_id=29, physics_device="cuda:0"), 29, 0, {})
    assert gpu["applied"] is False and gpu["note"] == "contact repairs are only defined for CPU physics"
    # Layout 29 at evaluation seed 1 holds no digit 3 asset: installed, nothing repaired, and it says so.
    empty = contact_repairs.reset_record(dict(base, task="arrange_largest_number", layout_id=29, eval_seed=1), 29, 0, {})
    assert empty["applied"] is False and empty["selection"]["selected"] is True
    assert empty["note"] == "the loaded scene holds none of the assets this repair was made for"
    why = contact_repairs.reset_record(dict(base, task="fill_egg_holder", layout_id=3), 3, 0, {}, "the loaded scene is not ...")
    assert why["note"] == "the loaded scene is not ..."
    # A layout schedule: the layout that was loaded is the one that is judged.
    assert contact_repairs.reset_record(dict(base, task="sweep_blocks", layout_id=27, layout_schedule=[27, 5]), 5, 2, {})[
        "tested_on_this_eval_seed_and_layout"] is False


def test_tested_layouts_are_remembered_per_task_and_seed():
    tested = contact_repairs.tested
    assert tested("arrange_largest_number", 0, 29) and not tested("arrange_largest_number", 1, 29)
    assert tested("fill_egg_holder", 1, 26) and tested("fill_egg_holder", 2, 43) and not tested("fill_egg_holder", 0, 43)
    assert tested("press_by_number", 2, 64) and tested("insert_tubes", 0, 54) and not tested("insert_tubes", 0, 55)
    assert tested("play_Xylophone", 1, 10) and tested("play_Xylophone", 0, 11) and not tested("play_Xylophone", 0, 10)
    assert contact_repairs.status({"task": "play_Xylophone", "physics_device": "cpu", "layout_id": 3})["selected"] is False
    assert contact_repairs.status({"task": "play_Xylophone", "physics_device": "cpu", "layout_id": 10, "eval_seed": 1})["selected"] is True
    assert contact_repairs.status({"task": "play_Xylophone", "physics_device": "cpu", "layout_id": 3, "robot": "arx_x5"})[
        "reason"] == "contact repairs are only defined for the B601"
    assert contact_repairs.status({"task": "press_by_number", "physics_device": "cpu", "layout_id": 64})[
        "tested_layouts_seed_not_recorded"] == "0..64"


def test_xylophone_targets_are_the_two_checked_assets_at_unit_scale_and_layout_mass(tmp_path, monkeypatch):
    mallet, sha_m = asset(tmp_path, "mallet.usdz", b"mallet")
    bars, sha_x = asset(tmp_path, "bars.usdz", b"xylophone")
    monkeypatch.setattr(xylophone_contact_physics, "ASSETS", {"mallet": sha_m, "xylophone": sha_x})
    ok = xylophone_contact_physics.is_target
    assert ok("mallet", mallet, (1., 1., 1.), .02) and ok("xylophone", bars, [1, 1, 1], 0.)
    assert not ok("mallet", bars, (1., 1., 1.), .02) and not ok("mallet", mallet, (1., 1., 1.), .03)
    assert not ok("mallet", mallet, (1., 2., 1.), .02) and not ok("mallet_stand", mallet, (1., 1., 1.), .02)
    assert not ok("mallet", str(tmp_path / "gone"), (1., 1., 1.), .02)

    def manager(mallet_file):
        return SimpleNamespace(num_envs=1, config={"env0": {
            "Rigid": {"mallet": [{"prim_path": "/W/rigid/mallet/mallet_0_1", "usd_path": mallet_file, "scale": [1., 1., 1.], "physics": {"mass": .02}}]},
            "Geometry": {"xylophone": [{"prim_path": "/W/geometry/xylophone/xylophone_0_1", "usd_path": bars, "scale": [1., 1., 1.], "physics": {"mass": 0.}}]}}})

    assert len(xylophone_contact_physics.declared(manager(mallet))) == 2
    assert xylophone_contact_physics.declared(manager(bars)) == {"/W/geometry/xylophone/xylophone_0_1"}
    wrap = xylophone_contact_physics.for_config(dict(task="play_Xylophone", robot="b601", physics_device="cpu", eval_seed=1,
                                                     layout_id=10, output_root=str(tmp_path)))
    env = wrap(Base)()
    env.scene_manager = manager(mallet)
    assert env.expected_contact_records == 2 and env.contact_repair_detail is None
    assert xylophone_contact_physics.for_config(dict(task="play_Xylophone", physics_device="cpu", layout_id=10, eval_seed=1,
                                                     layout_schedule=[10, 11], output_root=str(tmp_path))) is None


def test_the_signature_files_are_the_ones_in_the_asset_library():
    """The hashes in the tables are those of the files the layouts resolve to (skipped where the library is absent)."""
    from pathlib import Path
    library = Path(__file__).resolve().parents[3] / "ora-runtime/robodojo-runtime/assets/Assets/Object/RoboDojo"
    files = {("Rigid", "number", 13): contact_repairs.RIGID_ASSETS["arrange_largest_number"][("rigid", "number")][13],
             ("Rigid", "egg", 0): contact_repairs.RIGID_ASSETS["fill_egg_holder"][("rigid", "egg")][0],
             ("Rigid", "broom_shovel", 0): contact_repairs.RIGID_ASSETS["sweep_blocks"][("rigid", "broom_shovel")][0],
             ("Rigid", "test_tube", 2): contact_repairs.RIGID_ASSETS["insert_tubes"][("rigid", "test_tube")][2],
             ("Articulation", "SpringButton", 2): contact_repairs.BUTTON_ASSETS[2],
             ("Articulation", "SpringButton", 3): contact_repairs.BUTTON_ASSETS[3],
             ("Rigid", "mallet", 0): xylophone_contact_physics.ASSETS["mallet"],
             ("Geometry", "xylophone", 0): xylophone_contact_physics.ASSETS["xylophone"]}
    if not library.is_dir():
        pytest.skip("asset library not present")
    for (group, category, model), sha in files.items():
        path = library / group / category / f"{model:05d}" / "object.usdz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, path

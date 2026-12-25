"""Contact corrections for supported B601 physics scenes, selected by the assets that are actually in the scene.

Until v0.5.0 a repair was switched on by layout number. Since v0.5.1 (user 2026-11-29: "从'看布局编号'改成'看场景里实际
出现的是哪个物体'") it is switched on when the loaded scene holds the asset the repair was made for: same model of the
category, same USD file (SHA-256), unit scale, and for the egg scene the same masses and materials. The layouts a repair
was tested on are kept only to say, in the record of each reset, whether this one is among them.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import re


#: Layouts each repair was tested on. The evaluation seed was not recorded for these.
TESTED_LAYOUTS = {"fill_egg_holder": (26,), "press_by_number": range(65), "insert_tubes": range(55),
                  "sweep_blocks": (4, 27)}
#: Tested (evaluation seed, layout) pairs.
TESTED_PAIRS = {"arrange_largest_number": ((0, 29),), "fill_egg_holder": ((0, 8), (2, 43))}
TASKS = frozenset(TESTED_LAYOUTS) | frozenset(TESTED_PAIRS)
#: task -> (folder of the prim path, category) -> model index -> SHA-256 of the asset file the repair was made for.
RIGID_ASSETS = {
    "arrange_largest_number": {("rigid", "number"): {13: "2da3101769b9b985f395dfbef07b5f5cd47d937431e841b6cdecbdf76ad07c4c"}},
    "fill_egg_holder": {("rigid", "egg"): {0: "867733884c64ee06b16374c7228e328824a16538d780f2ed2f61b889a8fc872d"}},
    "sweep_blocks": {("rigid", "broom_shovel"): {0: "d0a7c11437705ab739d8fbc9e580a35f754126176f77776d5ed706171b221218"}},
    "insert_tubes": {("rigid", "test_tube"): {2: "e7ef90e9bf1fa1db63359c5317d6bd990dcb3475576478741fead8f6977e004e"}},
}
#: SpringButton models of the button scene (two of model 2, one of model 3) and their asset files.
BUTTON_ASSETS = {2: "0b5e0adeeaa15179b3ab14a56a581c960fe118d4917957b6914e3ecdd7a1330d",
                 3: "4be7c9213bff9aceaa5ea385707aeeb7b982bc63bed891a14ad95812e256aecd"}
#: Records that do not come from a spawned rigid object (robot fingers, the articulated holder, the buttons).
EXTRA_RECORDS = {"fill_egg_holder": 2, "sweep_blocks": 1, "press_by_number": 1}
EGG_HOLDER_LAYOUT_26 = "/World/envs/env_0/articulation/egg_holder/egg_holder_0_7"


@lru_cache(maxsize=None)
def _file_sha256(path):
    with Path(path).resolve(strict=True).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _unit_scale(scale):
    return scale is None or tuple(float(value) for value in scale) == (1., 1., 1.)


def rigid_target(task, prim_path, asset, scale=None):
    """True when this spawned object is the asset a repair of this task was made for."""
    parts = Path(str(prim_path)).parts
    if len(parts) < 3:
        return False
    models = RIGID_ASSETS.get(task, {}).get(tuple(parts[-3:-1]))
    name = re.fullmatch(re.escape(parts[-2]) + r"_(\d+)_\d+", parts[-1])
    if not models or name is None or int(name[1]) not in models or not _unit_scale(scale):
        return False
    try:
        return _file_sha256(str(asset)) == models[int(name[1])]
    except OSError:
        return False


def tested(task, eval_seed, layout):
    """Whether the repair of this task was tested on this evaluation seed and layout."""
    if task == "play_Xylophone":
        import xylophone_contact_physics
        return (eval_seed, layout) in xylophone_contact_physics.LAYOUTS
    return layout in TESTED_LAYOUTS.get(task, ()) or (eval_seed, layout) in TESTED_PAIRS.get(task, ())


def _digit_layer(source, directory, name, mass):
    from pxr import Usd, UsdGeom
    import digit_contact_physics

    source = Path(source).resolve(strict=True)
    layer = directory / f"{name}.usda"
    original = Usd.Stage.Open(str(source))
    stage = Usd.Stage.CreateNew(str(layer))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    root = stage.DefinePrim(f"/{name}")
    root.GetReferences().AddReference(str(source))
    stage.SetDefaultPrim(root)
    changed = digit_contact_physics.apply(root, mass_kg=mass, speculative=True, decompose=False)
    if not changed or not stage.GetRootLayer().Save():
        raise RuntimeError(f"Could not prepare contact asset {layer}")
    return str(layer), changed


def _instances(env):
    manager = env.scene_manager
    return [manager.config[f"env{i}"] for i in range(getattr(manager, "num_envs", 1))]


def _declared(env, task):
    """Prim paths of the rigid objects of the loaded layout that a repair of this task targets.

    Read from the layout the scene manager resolved, so it does not depend on what was spawned."""
    found = set()
    try:
        for instance in _instances(env):
            for (folder, category) in RIGID_ASSETS.get(task, {}):
                for obj in instance.get(folder.capitalize(), {}).get(category, []):
                    if rigid_target(task, obj["prim_path"], obj["usd_path"], obj.get("scale")):
                        found.add(str(obj["prim_path"]))
    except (AttributeError, KeyError, TypeError):
        return set()
    return found


def _buttons(instance):
    """Raise unless the scene holds the three stock, unit-scale SpringButtons the fit was made for."""
    buttons = instance["Articulation"]["SpringButton"]
    if sorted(obj["category_idx"] for obj in buttons) != [2, 2, 3]:
        raise ValueError("Expected two SpringButton model 2 and one model 3")
    for obj in buttons:
        if not _unit_scale(obj.get("scale")) or _file_sha256(str(obj["usd_path"])) != BUTTON_ASSETS[obj["category_idx"]]:
            raise ValueError("Unverified SpringButton asset or scale")


def scene_state(env, task):
    """What the loaded scene offers this task's repair: {"ok", "reason", "holder"}. Cached per loaded layout."""
    layout = env.harness_loaded_layout_id
    cached = getattr(env, "_contact_scene_state", None)
    if cached is not None and cached[0] == layout:
        return cached[1]
    state = {"ok": True, "reason": None, "holder": None}
    try:
        if task == "fill_egg_holder":
            # Layout 26 is the layout the repair was first made on; its holder path is kept as it was tested.
            state["holder"] = (EGG_HOLDER_LAYOUT_26 if layout == 26
                               else _cross_layout_egg_holder(env.scene_manager.config["env0"]))
        elif task == "press_by_number":
            _buttons(env.scene_manager.config["env0"])
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
        state.update(ok=False, reason=f"the loaded scene is not the one this repair was made for: {error}")
    env._contact_scene_state = (layout, state)
    return state


def _bind_asset_creation(env, task, output, layers):
    manager = env.scene_manager
    if hasattr(manager, "_original_contact_create"):
        return
    original = manager.create_scene_object
    manager._original_contact_create = original
    if task == "arrange_largest_number":
        original_reload = manager.reload_env_scene

        def reload_digit_scene(env_id, *args, **kwargs):
            # CPU reset destroys and respawns these bodies. A previous receipt
            # must not satisfy the audit if this spawn skips the target.
            root = Path(str(manager.layout_manager.env_roots[env_id]))
            for path in list(env.contact_corrections):
                if Path(path).is_relative_to(root):
                    del env.contact_corrections[path]
            return original_reload(env_id, *args, **kwargs)

        manager.reload_env_scene = reload_digit_scene

    def create(env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        if rigid_target(task, prim_path, asset_to_spawn, scale) and scene_state(env, task)["ok"]:
            category = Path(str(prim_path)).parts[-2]
            physics = inst_cfg["physics"]
            mass = float(physics["mass"])
            egg = category == "egg"
            # Match RoboDojo's rigid-body material options at initial PhysX creation.
            material = ((float(physics.get("static_friction", 0.6)),
                         float(physics.get("dynamic_friction", 1.5)),
                         float(physics.get("restitution", 0.0))) if egg else None)
            key = (str(asset_to_spawn), mass, material)
            if key not in layers:
                directory = output / "contact-assets"
                directory.mkdir(exist_ok=True)
                if egg:
                    from egg_contact_physics import write_asset_layer
                    layer = str(directory / f"egg-{len(layers)}.usdc")
                    edits = write_asset_layer(asset_to_spawn, layer, mass, refine_shell=True,
                                              match_mass=True, material=material)
                elif category == "test_tube":
                    from tube_contact_physics import write_layer
                    layer = str(directory / f"tube-{len(layers)}.usdc")
                    edits = write_layer(asset_to_spawn, layer)
                elif category == "broom_shovel":
                    from sweep_contact_physics import write_pan_layer
                    layer = str(directory / f"dustpan-{len(layers)}.usdc")
                    edits = write_pan_layer(asset_to_spawn, layer, mass)
                else:
                    layer, edits = _digit_layer(asset_to_spawn, directory, Path(str(prim_path)).name, mass)
                layers[key] = dict(source=str(asset_to_spawn), layer=layer, edits=edits)
            env.contact_corrections[str(prim_path)] = layers[key]
            asset_to_spawn = layers[key]["layer"]
        return original(env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)

    manager.create_scene_object = create


def _cross_layout_egg_holder(instance):
    """Require the two audited USD files and exactly the stock, unit-scale physical actors."""
    eggs = instance["Rigid"]["egg"]
    holders = instance["Articulation"]["egg_holder"]
    if len(eggs) != 4 or len(holders) != 1:
        raise ValueError("Expected four eggs and one holder")
    if {o["label"] for o in eggs} != {"target0", "target1", "target2", "target3"}:
        raise ValueError("Unverified egg labels")
    expected = {'egg': '867733884c64ee06b16374c7228e328824a16538d780f2ed2f61b889a8fc872d', 'egg_holder': '417f7b067e13f5371c84164daf2d597dd29b7d96f7af8c3952758695e400f830'}
    sources = {}
    for key, group in (("egg", eggs), ("egg_holder", holders)):
        for obj in group:
            if obj["category"] != key or obj["category_idx"] != 0 or tuple(obj["scale"]) != (1, 1, 1):
                raise ValueError("Unverified egg or holder asset and scale")
            source = Path(obj["usd_path"]).resolve(strict=True)
            if source not in sources:
                with source.open("rb") as handle:
                    sources[source] = hashlib.file_digest(handle, "sha256").hexdigest()
            if sources[source] != expected[key]:
                raise ValueError("Unverified egg or holder source fingerprint")
    for egg in eggs:
        p = egg["physics"]
        if (p["mass"], p.get("static_friction", 0.6), p.get("dynamic_friction", 1.5),
                p.get("restitution", 0.0)) != (0.3, 0.6, 1.5, 0.0):
            raise ValueError("Unverified egg mass or contact material")
    if holders[0]["physics"].get("fixed_base") is not False:
        raise ValueError("Expected the movable stock holder")
    return str(holders[0]["prim_path"])


def _supports_device(task, device):
    return device == "cpu" or (task == "fill_egg_holder" and device == "cuda:0")


def status(config):
    """Why a run does or does not get a contact repair (host record; written by the adapter at every reset).

    `selected` says that the repair code is installed for this task, robot and physics device. What it does is decided
    by the assets in the loaded scene and recorded next to it (`applied`, the corrections themselves)."""
    task = config["task"]
    out = {"task": task, "eval_seed": config.get("eval_seed", 0), "layout_id": config.get("layout_id"),
           "robot": config.get("robot", "b601"), "physics_device": config.get("physics_device"),
           "selected_by": "assets in the loaded scene (model, file SHA-256, unit scale)"}
    if task == "play_Xylophone":
        import xylophone_contact_physics
        out["tested_eval_seed_layout_pairs"] = [list(pair) for pair in sorted(xylophone_contact_physics.LAYOUTS)]
    elif task in TASKS:
        layouts = list(TESTED_LAYOUTS.get(task, ()))
        out["tested_layouts_seed_not_recorded"] = layouts if len(layouts) <= 8 else f"0..{len(layouts) - 1}"
        out["tested_eval_seed_layout_pairs"] = [list(pair) for pair in TESTED_PAIRS.get(task, ())]
    else:
        return dict(out, has_repair_entry=False, selected=False, reason="no contact repair is defined for this task")
    if out["robot"] != "b601":
        reason = "contact repairs are only defined for the B601"
    elif not _supports_device(task, out["physics_device"]):
        reason = "contact repairs are only defined for CPU physics"
    elif task == "play_Xylophone" and config.get("layout_schedule"):
        reason = "the xylophone repair is not defined for a layout schedule"
    elif task == "play_Xylophone" and not tested(task, out["eval_seed"], out["layout_id"]):
        reason = ("the xylophone repair is limited to the evaluation seed and layout pairs it was tested on: on seed 0 "
                  "layout 5 the repaired mallet did not stay still on its stand (host check 2026-11-29)")
    else:
        reason = None
    return dict(out, has_repair_entry=True, selected=reason is None, reason=reason or "selected")


def reset_record(config, loaded_layout, expected, corrections, detail=None):
    """The `task-contact-physics.json` of one reset, or None for a task without any repair entry."""
    why = status(config)
    if not why["has_repair_entry"]:
        return None
    applied = bool(expected)
    here = tested(why["task"], why["eval_seed"], loaded_layout)
    if why["task"] == "fill_egg_holder" and why["physics_device"] == "cuda:0":
        here = False
    if applied:
        note = "applied" if here else "applied; the repair was not tested on this evaluation seed and layout"
    elif not why["selected"]:
        note = why["reason"]
    else:
        note = detail or "the loaded scene holds none of the assets this repair was made for"
    device_note = {}
    if why["task"] == "fill_egg_holder" and why["physics_device"] == "cuda:0":
        device_note["scientific_device_comparison"] = "CUDA egg physics is diagnostic. CPU is the reference device for cross-version comparisons. The fixed-load fixture produced different contact forces and empty CUDA native contact headers under confirmed load. Filtered tensor forces are a separate channel."
    return {**device_note, "task": why["task"], "layout": loaded_layout, "eval_seed": why["eval_seed"], "applied": applied,
            "tested_on_this_eval_seed_and_layout": here, "expected_records": int(expected), "note": note,
            "selection": why, "corrections": corrections}


def for_config(config):
    """Return the scene wrapper for the task, robot and physics device the repairs were made for.

    The layout number no longer decides anything: the wrapper looks at the assets of the scene it finds."""
    task = config["task"]
    if task == "play_Xylophone":
        import xylophone_contact_physics
        return xylophone_contact_physics.for_config(config)
    if task not in TASKS or config.get("robot", "b601") != "b601" or not _supports_device(task, config.get("physics_device")):
        return None
    output = Path(config["output_root"])

    def wrap(base):
        layers = {}

        class ContactScene(base):
            @property
            def contact_repair_detail(self):
                return scene_state(self, task)["reason"]

            @property
            def expected_contact_records(self):
                if not scene_state(self, task)["ok"]:
                    return 0
                declared = _declared(self, task)
                if task in RIGID_ASSETS:
                    unexpected = {path for path in self.contact_corrections
                                  if path not in ("holder", "fingers", "buttons")} - declared
                    if unexpected:
                        raise RuntimeError(f"Unexpected contact corrections: {sorted(unexpected)}")
                    if not declared:
                        return 0
                return len(declared) + EXTRA_RECORDS.get(task, 0)

            def _post_setup_scene(self, sim):
                # On CPU the scene manager creates rigid objects after this hook, and
                # recreates them on reset. Give PhysX the corrected asset at first
                # reference. Recooking a live shape invalidates the robot tensor views.
                if task != "press_by_number":
                    _bind_asset_creation(self, task, output, layers)
                self.contact_corrections = {}
                self._contact_scene_state = None
                super()._post_setup_scene(sim)
                state = scene_state(self, task)
                if not state["ok"] or (task in RIGID_ASSETS and not _declared(self, task)):
                    return
                if task == "fill_egg_holder":
                    import egg_finger_contact
                    import egg_tray_contact
                    import omni.usd

                    stage = omni.usd.get_context().get_stage()
                    # The tray and both robots are articulated. They already exist here,
                    # before the first physics step, and persist across same-layout resets.
                    self.contact_corrections["holder"] = egg_tray_contact.apply(stage, state["holder"])
                    self.contact_corrections["fingers"] = egg_finger_contact.apply(stage)
                elif task == "sweep_blocks":
                    import omni.usd
                    from sweep_contact_physics import apply_robot
                    self.contact_corrections["fingers"] = apply_robot(omni.usd.get_context().get_stage())
                elif task == "press_by_number":
                    import button_press_physics
                    import omni.usd
                    self.contact_corrections["buttons"] = button_press_physics.apply(omni.usd.get_context().get_stage())

        return ContactScene
    return wrap

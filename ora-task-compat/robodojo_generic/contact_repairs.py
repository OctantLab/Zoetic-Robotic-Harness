"""Task- and layout-specific contact corrections for the B601 CPU physics scenes."""
from pathlib import Path
import hashlib


LAYOUTS = {"arrange_largest_number": (29,), "fill_egg_holder": (26,),
           "press_by_number": range(65), "insert_tubes": range(55), "sweep_blocks": (4, 27)}
DIGIT_INSTANCE = "number_13_3"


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


def _bind_asset_creation(env, task, layouts, output, layers):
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
        path = Path(str(prim_path))
        digit = task == "arrange_largest_number" and path.parts[-3:] == ("rigid", "number", DIGIT_INSTANCE)
        egg = task == "fill_egg_holder" and path.parts[-3:-1] == ("rigid", "egg")
        pan = task == "sweep_blocks" and path.parts[-3:-1] == ("rigid", "broom_shovel")
        tube = (task == "insert_tubes" and path.parts[-3:-1] == ("rigid", "test_tube")
                and path.name in ("test_tube_2_1", "test_tube_2_2", "test_tube_2_3"))
        if env.harness_loaded_layout_id in layouts and (digit or egg or pan or tube):
            physics = inst_cfg["physics"]
            mass = float(physics["mass"])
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
                elif tube:
                    from tube_contact_physics import write_layer
                    layer = str(directory / f"tube-{len(layers)}.usdc")
                    edits = write_layer(asset_to_spawn, layer)
                elif pan:
                    from sweep_contact_physics import write_pan_layer
                    layer = str(directory / f"dustpan-{len(layers)}.usdc")
                    edits = write_pan_layer(asset_to_spawn, layer, mass)
                else:
                    layer, edits = _digit_layer(asset_to_spawn, directory, path.name, mass)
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


def status(config):
    """Why a run does or does not get a contact repair (host record; written by the adapter at every reset).

    `selected` only says that the wrapper is installed for this task, robot, physics device and layout; whether it
    changed anything in the loaded scene is recorded next to it (`applied`, the corrections themselves)."""
    task = config["task"]
    out = {"task": task, "eval_seed": config.get("eval_seed", 0), "layout_id": config.get("layout_id"),
           "robot": config.get("robot", "b601"), "physics_device": config.get("physics_device")}
    if task == "play_Xylophone":
        import xylophone_contact_physics
        pairs = sorted(xylophone_contact_physics.LAYOUTS)
        tested = (out["eval_seed"], out["layout_id"]) in xylophone_contact_physics.LAYOUTS
        out.update(has_repair_entry=True, tested_eval_seed_layout_pairs=[list(pair) for pair in pairs])
    elif task in LAYOUTS:
        layouts = list(LAYOUTS[task])
        if task == "fill_egg_holder":
            extra = {0: 8, 2: 43}.get(config.get("eval_seed"))
            layouts += [extra] if extra is not None else []
        tested = out["layout_id"] in layouts or bool(config.get("layout_schedule"))
        # Layout ids are listed without the evaluation seed they were tested on (only the egg cross-layout entries
        # and the xylophone entries are keyed by seed).
        out.update(has_repair_entry=True, layouts_with_repair=layouts if len(layouts) <= 8 else f"0..{len(layouts) - 1}")
    else:
        return dict(out, has_repair_entry=False, selected=False, reason="no contact repair is defined for this task")
    if out["robot"] != "b601":
        reason = "contact repairs are only defined for the B601"
    elif out["physics_device"] != "cpu":
        reason = "contact repairs are only defined for CPU physics"
    elif task == "play_Xylophone" and config.get("layout_schedule"):
        reason = "the xylophone repair is not defined for a layout schedule"
    elif not tested:
        reason = "this evaluation seed and layout are not in the repair table"
    else:
        reason = None
    return dict(out, selected=reason is None, reason=reason or "selected")


def reset_record(config, loaded_layout, expected, corrections):
    """The `task-contact-physics.json` of one reset, or None for a task without any repair entry."""
    why = status(config)
    if not why["has_repair_entry"]:
        return None
    applied = bool(expected)
    if applied:
        note = "applied"
    elif not why["selected"]:
        note = why["reason"]
    elif loaded_layout != why["layout_id"] and config.get("layout_schedule"):
        note = "the layout loaded by this reset is not in the repair table"
    else:
        note = "selected, but the loaded layout contains nothing this repair targets"
    return {"task": why["task"], "layout": loaded_layout, "eval_seed": why["eval_seed"], "applied": applied,
            "expected_records": int(expected), "note": note, "selection": why, "corrections": corrections}


def for_config(config):
    """Return the scene wrapper only for task/embodiment/device combinations we tested."""
    task = config["task"]
    if task == "play_Xylophone":
        import xylophone_contact_physics
        return xylophone_contact_physics.for_config(config)
    if task not in LAYOUTS or config.get("robot", "b601") != "b601" or config.get("physics_device") != "cpu":
        return None
    layouts = LAYOUTS[task]
    if task == "fill_egg_holder":
        tested = {0: 8, 2: 43}.get(config.get("eval_seed"))
        if tested is not None:
            layouts = (*layouts, tested)
    if config.get("layout_id") not in layouts and not config.get("layout_schedule"):
        return None
    output = Path(config["output_root"])

    def wrap(base):
        layers = {}

        class ContactScene(base):
            @property
            def expected_contact_records(self):
                if self.harness_loaded_layout_id not in layouts:
                    return 0
                if task == "arrange_largest_number":
                    # The loaded layout has resolved instance names before CPU
                    # rigid bodies are spawned. It is independent of spawn receipts.
                    manager = self.scene_manager
                    declared = {
                        str(obj["prim_path"])
                        for i in range(manager.num_envs)
                        for obj in manager.config[f"env{i}"]["Rigid"]["number"]
                        if obj["inst_name"] == DIGIT_INSTANCE
                    }
                    unexpected = self.contact_corrections.keys() - declared
                    if unexpected:
                        raise RuntimeError(f"Unexpected digit contact corrections: {sorted(unexpected)}")
                    return len(declared)
                return {"fill_egg_holder": 6, "sweep_blocks": 2, "insert_tubes": 3}.get(task, 1)

            def _post_setup_scene(self, sim):
                # On CPU the scene manager creates rigid objects after this hook, and
                # recreates them on reset. Give PhysX the corrected asset at first
                # reference. Recooking a live shape invalidates the robot tensor views.
                if task != "press_by_number":
                    _bind_asset_creation(self, task, layouts, output, layers)
                self.contact_corrections = {}
                super()._post_setup_scene(sim)
                if self.harness_loaded_layout_id not in layouts:
                    return
                if task == "fill_egg_holder":
                    import egg_finger_contact
                    import egg_tray_contact
                    import omni.usd

                    stage = omni.usd.get_context().get_stage()
                    # The tray and both robots are articulated. They already exist here,
                    # before the first physics step, and persist across same-layout resets.
                    holder = "/World/envs/env_0/articulation/egg_holder/egg_holder_0_7"
                    if self.harness_loaded_layout_id != 26:
                        holder = _cross_layout_egg_holder(self.scene_manager.config["env0"])
                    self.contact_corrections["holder"] = egg_tray_contact.apply(stage, holder)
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

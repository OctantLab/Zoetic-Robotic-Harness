"""Host-only, read-only samples of native fluid positions and live vessel frames."""
from functools import wraps
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def vector(value, size):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=float).reshape(size)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite vessel pose")
    return arr.tolist()


def capture(env, run_dir, phase):
    """Persist a frozen-step sample or its explicit missing-data record."""
    import carb
    from pxr import UsdGeom, UsdPhysics

    root = Path(run_dir) / "private-fluid-readback"
    root.mkdir(mode=0o700, exist_ok=True)
    manager = env.scene_manager.layout_manager
    step = int(env.sim.sim.current_time_step_index)
    meta = dict(schema="zrh.fluid-sample.v1", phase=phase, physics_step=step,
                device=str(env.scene_manager.device), quantity_unit="particle count",
                position_source="UsdGeom.PointInstancer.positions", vessels={}, missing={},
                suppress_readback=carb.settings.get_settings().get("/physics/suppressReadback"))
    for label in ("cup", "bottle"):
        try:
            pos, quat = manager.get_instance_pose(0, label=label, relative=False)
            meta["vessels"][label] = dict(world_m=vector(pos, 3), orientation_wxyz=vector(quat, 4))
        except Exception as exc:
            meta["missing"][label] = repr(exc)
    points = None
    try:
        instance = manager.get_scene_object(0, manager.get_instance_name(0, "wine"))
        instancer = instance.point_instancer
        prim = instancer.GetPrim()
        stage = prim.GetStage()
        meta["physics_scenes"] = {}
        for scene in stage.Traverse():
            if scene.IsA(UsdPhysics.Scene):
                attr = scene.GetAttribute("physxScene:enableGPUDynamics")
                enabled = attr.Get() if attr and attr.IsValid() else None
                meta["physics_scenes"][str(scene.GetPath())] = {"enable_gpu_dynamics": enabled}
        unit = float(UsdGeom.GetStageMetersPerUnit(stage))
        meta.update(prim_path=str(prim.GetPath()), scene_meters_per_unit=unit,
                    particle_system=str(instance.particle_system_path))
        if not np.isclose(unit, 1.0):
            raise ValueError(f"unsupported stage length unit {unit}")
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), dtype=float)
        array = np.asarray(instancer.GetPositionsAttr().Get(), dtype=np.float32)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("invalid live particle frame")
        if array.ndim != 2 or array.shape[1] != 3 or not len(array) or not np.isfinite(array).all():
            raise ValueError("missing or nonfinite particle positions")
        points = np.ascontiguousarray(array)
        meta.update(local_to_world_row_matrix=matrix.tolist(), particle_count=len(points),
                    point_bytes_sha256=hashlib.sha256(points.tobytes()).hexdigest())
    except Exception as exc:
        meta["missing"]["particles"] = repr(exc)
    meta["end_physics_step"] = int(env.sim.sim.current_time_step_index)
    if meta["end_physics_step"] != step:
        meta["missing"]["clock"] = "clock advanced during read"
    if points is not None:
        filename = f"{phase}-step-{step}.npz"
        temp = root / (filename + ".tmp")
        with temp.open("wb") as output:
            np.savez_compressed(output, local_positions_m=points)
        os.replace(temp, root / filename)
        meta["particle_archive"] = filename
    meta["sample_complete"] = not meta["missing"]
    path = root / f"{phase}.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
    os.replace(temp, path)


def instrument_native_settle(env, run_dir):
    """Bracket the original RoboDojo stability test without advancing simulation."""
    manager = env.scene_manager.layout_manager
    original = manager.check_layout_stability
    if getattr(original, "_fluid_samples", False):
        return
    calls = 0

    @wraps(original)
    def check(current_env, *args, **kwargs):
        nonlocal calls
        calls += 1
        prefix = f"native-settle-{calls:03d}"
        capture(current_env, run_dir, prefix + "-start")
        try:
            return original(current_env, *args, **kwargs)
        finally:
            capture(current_env, run_dir, prefix + "-end")

    check._fluid_samples = True
    manager.check_layout_stability = check

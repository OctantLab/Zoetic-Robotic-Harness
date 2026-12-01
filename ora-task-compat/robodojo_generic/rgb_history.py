"""M04. Clear DLSS colour history at a three-camera capture boundary."""
from contextlib import contextmanager
import json
import time

RESET = "/rtx-transient/post/dlss/forceParamReset"


@contextmanager
def capture(session, channel, clock, settings=None):
    if settings is None:
        import carb.settings
        settings = carb.settings.get_settings()
    started = time.perf_counter()
    step = int(clock())
    previous = settings.get(RESET)
    if type(previous) is not bool:
        raise RuntimeError(f"native camera DLSS reset control unavailable: {previous!r}")
    row = {"channel": channel, "physics_step_before": step, "setting": RESET,
           "previous": previous, "captured": False}
    try:
        settings.set_bool(RESET, True)
        row["enabled_readback"] = settings.get(RESET)
        if row["enabled_readback"] is not True:
            raise RuntimeError("native camera DLSS reset readback failed")
        yield row
        # Use the frame clocks already attached to the camera render products.
        # No scene object, instance ID or evaluation is needed to refresh RGB.
        stamps = []
        for view in session.environment.capture_manager.tiled_cameras:
            ref = view._harness_reference_time.get_data()
            stamps.append({"product": str(view._render_product_path),
                           "reference_time": [int(ref["referenceTimeNumerator"]),
                                              int(ref["referenceTimeDenominator"])]})
        row["render_products"] = stamps
        row["captured"] = True
    finally:
        settings.set_bool(RESET, previous)
        row["restored_readback"] = settings.get(RESET)
        row["physics_step_after"] = int(clock())
        row["capture_wall_s"] = time.perf_counter() - started
        row["passed"] = (row["captured"] and row["restored_readback"] is previous
                         and row["physics_step_after"] == step)
        with (session.output_root / "rgb-history-refresh.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        if row["captured"] and not row["passed"]:
            raise RuntimeError("native RGB capture changed physics time or left the reset control active")


def synchronize_motion(session):
    """Synchronize RGB-only reads on the three native clocks, poses and robot geometry."""
    from ora.environment.backends.robodojo.camera_capture import physical_camera_pose, synchronize_render_products
    env = session.environment
    timeline = env.sim.sim
    receipt = synchronize_render_products(
        manager=env.capture_manager, render=env.render,
        physics_clock=lambda: int(timeline.current_time_step_index),
        simulation_time=lambda: float(timeline.current_time),
        physical_poses=lambda: [physical_camera_pose(camera, use_fabric=env.use_fabric)
                                for camera in env.camera_manager.cameras[0]],
        output_root=env.harness_output_root,
        simulation_time_offset_s=getattr(env, "harness_simulation_time_offset_s", None),
    )
    return {"render_calls": len(receipt["samples"]), "matched": receipt["matched"],
            "simulation_time_s": receipt["simulation_time_s"],
            "camera_times_s": [item["simulation_time_s"] for item in receipt["samples"][-1]["cameras"]]}

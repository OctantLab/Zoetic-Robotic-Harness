"""Defer USD-backed CUDA fluid until the saved bottle and table poses are restored."""
from functools import wraps


def install_cuda_fluid():
    from env.scene_manager.objects.fluid import FluidObject
    from env.scene_manager.scene_manager import SceneManager

    original = SceneManager.create_scene_object
    if getattr(original, '_usd_fluid_after_containers', False):
        return

    class DeferredFluid(FluidObject):
        def __init__(self, manager, env_id, key, factory):
            self.manager = manager
            self.env_id = env_id
            self.key = key
            self.factory = factory
            self.materialized = None

        def initialize(self):
            # The SDK initializes wearable/rigid wrappers before the offscreen
            # reset. There is intentionally no simulated fluid at that time.
            pass

        def apply_saved_pose(self):
            if self.materialized is not None:
                return self.materialized.apply_saved_pose()
            fluid = self.factory()
            fluid.initialize()
            # The SDK is iterating this dictionary's values. Replacing the
            # value under its existing key preserves the dictionary's size.
            collection = self.manager._fluid_objects[self.env_id]
            if collection.get(self.key) is not self:
                raise RuntimeError('Deferred fluid registration no longer matches the active layout')
            self.manager.register_scene_object(self.key, self.env_id, fluid)
            self.materialized = fluid

    @wraps(original)
    def create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        has_usd = str(asset_to_spawn).lower().endswith(('.usd', '.usda', '.usdc', '.usdz'))
        if manager.device.type != 'cuda' or inst_cfg.get('physics', {}).get('type') != 'fluid' or not has_usd:
            return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
        key = inst_cfg.get('inst_name')
        if not key:
            raise ValueError('Layout fluid lacks an instance name')
        def construct():
            return manager.instantiate_object_wrapper('fluid', prim_path, asset_to_spawn, None,
                                                      env_id, default_pos, default_ori, scale, inst_cfg)
        return DeferredFluid(manager, env_id, key, construct)

    create._usd_fluid_after_containers = True
    SceneManager.create_scene_object = create


def evaluate_live_particle_channel(*, count, solver_on_device, direct_gpu, validated_reader, benchmark_motion):
    """Vendor/device capability refers to a verified, version-specific, deliberately excited test."""
    if not count:
        return dict(available=False, code='liquid_not_materialized')
    if solver_on_device is False:
        return dict(available=False, code='particle_solver_absent')
    if direct_gpu and (not validated_reader or not benchmark_motion):
        return dict(available=False, code='live_gpu_particle_readback_unverified')
    if not validated_reader or not benchmark_motion:
        return dict(available=False, code='live_particle_reader_unverified')
    return dict(available=True, code='calibrated_particle_reader', reader=validated_reader)


def _local_particles(session):
    import numpy as np
    layout = session.environment.scene_manager.layout_manager
    wine = layout.get_scene_object(0, layout.get_instance_name(0, 'wine'))
    points = np.asarray(wine.point_instancer.GetPositionsAttr().Get(), dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Invalid liquid particle coordinates')
    return points


def remember_particle_start(session):
    """Host private. Capture actual local positions after the original stability gate."""
    from fluid_readback import capture
    capture(session.environment, session.output_root, "initial")
    session._liquid_start_step = int(session.environment.sim.sim.current_time_step_index)
    try:
        session._liquid_start_points = _local_particles(session).copy()
    except (AttributeError, KeyError, TypeError, ValueError):
        session._liquid_start_points = None


def particle_input_status(session):
    import carb
    import numpy as np
    direct = bool(carb.settings.get_settings().get('/physics/suppressReadback'))
    from fluid_readback import capture
    capture(session.environment, session.output_root, "final")
    initial_step = getattr(session, '_liquid_start_step', None)
    final_step = int(session.environment.sim.sim.current_time_step_index)
    if initial_step is None or final_step <= initial_step:
        return dict(available=False, code='distinct_source_steps_unavailable',
                    initial_step=initial_step, final_step=final_step)
    initial = getattr(session, '_liquid_start_points', None)
    try:
        final = _local_particles(session)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return dict(available=False, code='particle_data_unavailable', error=str(error))
    if initial is None or initial.shape != final.shape:
        return dict(available=False, code='particle_history_unavailable', total=len(final))
    motion = np.linalg.norm(final - initial, axis=1)
    p99 = float(np.quantile(motion, .99))
    unchanged = np.array_equal(initial, final)
    if unchanged or p99 < 1e-6:
        code = 'stale_direct_gpu_particle_input' if direct else 'particle_motion_unverified'
        return dict(available=False, code=code, original_particle_score_usable=False,
                    total=len(final), source='PointInstancer.positions', suppress_readback=direct,
                    local_positions_byte_identical=unchanged, p99_displacement_m=p99)
    return dict(available=True, code='particle_positions_advanced', original_particle_score_usable=True,
                total=len(final), source='PointInstancer.positions', suppress_readback=direct,
                local_positions_byte_identical=unchanged, p99_displacement_m=p99)

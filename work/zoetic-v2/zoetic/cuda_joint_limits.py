"""Process-local CUDA joint-limit initialization for the pinned RoboDojo runtime."""


def install_cuda_joint_limits(device):
    if not str(device).startswith("cuda"):
        return
    import numpy as np
    from env.scene_manager.objects import articulation as upstream
    from env.scene_manager.objects.geometry import GeometryObject
    from env.scene_manager.objects.rigid import RigidObject
    from env.scene_manager.objects.table import Table

    def initialize(obj):
        obj.physics_sim_view = upstream.SimulationManager.get_physics_sim_view()
        upstream.SingleArticulation.initialize(obj, physics_sim_view=obj.physics_sim_view)
        # RoboDojo only consumes joint limits. Isaac Sim 5.1's full DOF
        # metadata accessor also tries to assign CUDA efforts to a NumPy array.
        limits = obj._articulation_view.get_dof_limits()[0]
        if hasattr(limits, "detach"):
            limits = limits.detach().cpu().numpy()
        limits = np.asarray(limits, dtype=float)
        obj.upper_joint_positions = limits[:, 1].copy()
        obj.lower_joint_positions = limits[:, 0].copy()
        obj.initial_joint_positions = obj.get_current_joint_positions()
        obj.initial_drive_targets = obj._capture_drive_targets()
        obj.app = upstream.omni.kit.app.get_app()
        obj.app.update()

    def apply_default_velocities(obj):
        linear = obj._default_linear_velocity
        angular = obj._default_angular_velocity
        if linear is None and angular is None:
            return
        view = obj._articulation_view if isinstance(obj, upstream.ArticulationObject) else obj._rigid_prim_view
        velocity = view.get_velocities()
        if linear is not None:
            velocity[0, :3] = velocity.new_tensor(linear)
        if angular is not None:
            velocity[0, 3:] = velocity.new_tensor(angular)
        view.set_velocities(velocity)

    # USD geometry poses are built on the CPU. Preserve the original
    # relative-coordinate calculation with an origin on its operand's device.
    world_state = GeometryObject.get_state

    def geometry_state(obj, is_relative=False):
        result = world_state(obj, is_relative=False)
        if is_relative and hasattr(obj, "env_origin"):
            pose = result["root_pose"]
            origin = upstream.torch.as_tensor(obj.env_origin, device=pose.device, dtype=pose.dtype).reshape(-1)[:3]
            pose[:len(origin)] -= origin
        return result

    GeometryObject.get_state = geometry_state
    RigidObject._apply_default_velocities = apply_default_velocities
    Table._apply_default_velocities = apply_default_velocities
    upstream.ArticulationObject.initialize = initialize
    upstream.ArticulationObject._apply_default_velocities = apply_default_velocities


class HostLayoutPoses:
    """Expose CPU pose arrays to RoboDojo's NumPy-based reward parser."""

    def __init__(self, layout_manager):
        self._layout_manager = layout_manager

    def __getattr__(self, name):
        return getattr(self._layout_manager, name)

    def get_functional_points(self, *args, **kwargs):
        return type(self._layout_manager).get_functional_points(self, *args, **kwargs)

    def get_support_points(self, *args, **kwargs):
        return type(self._layout_manager).get_support_points(self, *args, **kwargs)

    def get_instance_pose(self, *args, **kwargs):
        pose = self._layout_manager.get_instance_pose(*args, **kwargs)
        return tuple(value.detach().cpu().numpy().copy() if hasattr(value, "detach") else value for value in pose)

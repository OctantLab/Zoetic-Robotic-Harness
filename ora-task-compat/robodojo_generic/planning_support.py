"""Explicit fixed-base/table allowed-contact pair; original robot spheres stay intact.

Only the table-only WORLD cost gets a temporary radius mask for fixed base_link.
Self collision, inter-arm screens and every moving link retain the full original
geometry. Additional/changed world obstacles fail closed instead of inheriting
this exception. No PhysX collision, drive or object setting is changed.
"""
RAW_FORWARD=None
_installed=False
# Optional finger/table pair (v0.3.2): against the table-only world the finger spheres are checked with this radius instead of
# their oversized 7.9 mm fit, so fingertips can be planned down to the support. None keeps the original radii.
FINGER_TABLE={'radius_m':None,'links':('gripper_left','gripper_right'),'report':{}}


def install():
    global RAW_FORWARD,_installed
    if _installed:return
    _installed=True
    import torch
    from dataclasses import replace
    from curobo._src.robot.types.kinematics_params import KinematicsParams
    from curobo._src.robot.types.collision_geometry import RobotCollisionGeometry
    from curobo._src.cost.cost_scene_collision import SceneCollisionCost
    original_geometry=KinematicsParams.get_robot_collision_geometry
    def geometry(params):
        descriptor=original_geometry(params)
        # CuRobo can collapse fixed/locked gripper links. Bind this task's
        # six-axis root model by its active joint contract, not retained links.
        if params.base_link=='base_link' and list(params.joint_names)==[f'joint{i}' for i in range(1,7)]:
            descriptor._stack_fixed_base_index=params.link_name_to_idx_map['base_link']
            if FINGER_TABLE['radius_m'] is not None:
                found={n:int(params.link_name_to_idx_map[n]) for n in FINGER_TABLE['links'] if n in params.link_name_to_idx_map}
                descriptor._stack_finger_indices=sorted(found.values())
                FINGER_TABLE['report'].update(links_found=found,links_missing=[n for n in FINGER_TABLE['links'] if n not in found])
        return descriptor
    KinematicsParams.get_robot_collision_geometry=geometry
    # Public solver FK clones its state. Preserve this routing tag across
    # descriptor copies while keeping the original tensors/copy operations.
    for method in ('clone','detach'):
        original=getattr(RobotCollisionGeometry,method)
        def copied(descriptor,_original=original):
            result=_original(descriptor)
            if hasattr(descriptor,'_stack_fixed_base_index'):
                result._stack_fixed_base_index=descriptor._stack_fixed_base_index
            if hasattr(descriptor,'_stack_finger_indices'):
                result._stack_finger_indices=descriptor._stack_finger_indices
            return result
        setattr(RobotCollisionGeometry,method,copied)
    RAW_FORWARD=SceneCollisionCost.forward
    def forward(cost,state,*args,**kwargs):
        descriptor=state.robot_collision_geometry
        index=getattr(descriptor,'_stack_fixed_base_index',None)
        if index is None:return RAW_FORWARD(cost,state,*args,**kwargs)
        scene=cost.config.scene_collision_checker.scene_model
        if isinstance(scene,list) or len(scene.objects)!=1 or scene.objects[0].name!='table':
            raise RuntimeError('Fixed-base support exception is restricted to the original table-only world')
        table=scene.objects[0]
        # v0.4: the base may stand on a pedestal (cell layout option), so the table top may also lie below the base plane.
        if not hasattr(table,'dims') or float(table.pose[2])+float(table.dims[2])/2>1e-6:
            raise RuntimeError('Fixed-base support exception requires the table top at or below the fixed base plane')
        if any(abs(float(v))>1e-6 for v in table.pose[3:][1:]) or abs(abs(float(table.pose[3]))-1)>1e-6:
            raise RuntimeError('Support exception requires an untilted static table')
        mask=(descriptor.link_sphere_idx_map==index).view(1,1,-1,1)
        spheres=state.robot_spheres
        radii=torch.where(mask,torch.full_like(spheres[...,3:],-100.),spheres[...,3:])
        fingers=getattr(descriptor,'_stack_finger_indices',None)
        if fingers and FINGER_TABLE['radius_m'] is not None:
            fmask=torch.zeros_like(mask)
            for i in fingers:fmask=fmask|(descriptor.link_sphere_idx_map==i).view(1,1,-1,1)
            small=torch.full_like(radii,float(FINGER_TABLE['radius_m']))
            radii=torch.where(fmask&(radii>small),small,radii)
            if 'finger_spheres' not in FINGER_TABLE['report']:
                FINGER_TABLE['report'].update(finger_spheres=int(fmask.sum().item()),radius_m=float(FINGER_TABLE['radius_m']))
        temporary=replace(state,robot_spheres=torch.cat((spheres[...,:3],radii),dim=-1))
        return RAW_FORWARD(cost,temporary,*args,**kwargs)
    SceneCollisionCost.forward=forward

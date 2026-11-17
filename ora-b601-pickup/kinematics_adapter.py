"""B601 robot-only planning checks. Never imports task geometry or past runs."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from self_collision_guard import B601SelfCollisionModel

def bind_collision_screens(session):
    """Use exactly the same locked finger pose as the CuRobo IK model.

    Upstream NumPy path screening otherwise assumes every unlisted joint is
    zero, whereas CuRobo locks B601 fingers at 50mm. This binds the same robot
    geometry to both screens. Fingers remain a frozen-open planning envelope,
    not a live tactile/contact or swept-finger collision certificate.
    """
    models={}
    for arm,robot in session.robots.items():
        planner=session.environment.robot_manager.ik_solver[robot.robot_name]
        k=planner.robot_cfg['robot_cfg']['kinematics']
        tree=ET.fromstring(Path(k['urdf_path']).read_text())
        for name,value in k.get('lock_joints',{}).items():
            j=tree.find(f"joint[@name='{name}']")
            if j is None or j.get('type')!='prismatic':
                raise ValueError('B601 locked-joint binding requires a source prismatic joint')
            # Joint translation is along the joint frame axis, rotated by its
            # existing origin rpy before adding to the parent-frame origin.
            from scipy.spatial.transform import Rotation
            o=j.find('origin');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
            rpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ')
            axis=np.fromstring(j.find('axis').get('xyz'),sep=' ')
            xyz+=Rotation.from_euler('xyz',rpy).apply(axis*float(value))
            o.set('xyz',' '.join(map(str,xyz)));j.set('type','fixed')
        text=ET.tostring(tree,encoding='unicode')
        models[arm]=B601SelfCollisionModel.from_solver_kinematics(k,urdf_text=text,active_joint_names=robot.arm_joints_name).configure_source_mesh_guard(text)
    session._self_collision_models=models
    session._inter_arm_screen=None
    # Same screen object upstream builds, with the pruned (identical-result) clearance; see self_collision_guard.
    from ora.environment.backends.robodojo import ik as _ik
    from self_collision_guard import B601InterArmScreen
    if not getattr(_ik.inter_arm_screen,'_b601_pruned',False):
        _original=_ik.inter_arm_screen
        def inter_arm_screen(active):
            screen=_original(active)
            if type(screen).__name__=='InterArmSphereScreen' and all(isinstance(m,B601SelfCollisionModel) for m in screen._models.values()):
                screen.__class__=B601InterArmScreen
            return screen
        inter_arm_screen._b601_pruned=True;_ik.inter_arm_screen=inter_arm_screen
    return {'finger_geometry':'CuRobo frozen-open lock_joints matched by path screen',
            'locked_joints':dict(k.get('lock_joints',{})),
            'additional_self_screen':'link3/link5 source collision convex-hull guard; refuses when the hulls touch (no margin from v0.4.45; 0.5 mm in v0.4.3 to v0.4.44)',
            'elbow_hull_allowance_m':__import__('self_collision_guard').ELBOW_HULL_ALLOWANCE_M,
            'claim_boundary':'robot spheres plus source mesh hull guard; not a scene or contact certificate'}

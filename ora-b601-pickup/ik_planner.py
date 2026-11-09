"""IK-only initialization for ORA's SDK-IK/joint-interpolation executor.

Keeps the upstream CuRobo solver, transforms, table/self collision checks,
32 seeds and 1mm/0.02rad tolerances. ORA sparse motion never uses the two
trajectory optimizers; eagerly warming those consumes >16GiB at 631 spheres.
Unsupported full-trajectory calls fail explicitly, never return a fake plan.
"""
import numpy as np
import yaml

def install():
    from env.robot_manager import robot_manager as rm
    from env.planner_manager.curobo_planner import CuroboPlanner
    from curobo.inverse_kinematics import InverseKinematics
    from curobo.types import DeviceCfg,ToolPoseCriteria
    class B601IKPlanner(CuroboPlanner):
        def __init__(self,robot_origin_pose,active_joints_name,all_joints,dt=None,yml_path=None,table_height=.74):
            from pathlib import Path
            self._b601_ik_only=Path(yml_path).resolve()==(Path(__file__).parent/'robot/curobo.yml').resolve()
            if not self._b601_ik_only:
                super().__init__(robot_origin_pose,active_joints_name,all_joints,dt,yml_path,table_height)
                return
            self.yml_path=yml_path;self.dt=dt;self.robot_origin_pose=robot_origin_pose
            self.active_joints_name=list(active_joints_name);self.all_joints=list(all_joints)
            with open(yml_path) as f:data=yaml.safe_load(f)
            self.frame_bias=data['planner']['frame_bias']
            self.robot_cfg,self.scene_model=self._build_robot_and_scene_cfg(data,table_height)
            c=self.robot_cfg['robot_cfg']['kinematics']['cspace']
            self.cspace_joint_names=list(c['joint_names'])
            self.cspace_retract_config=np.asarray(c['default_joint_position'],dtype=np.float32)
            self._active_to_cspace_idx=[self.cspace_joint_names.index(n) for n in active_joints_name]
            self.device_cfg=DeviceCfg();self.use_cuda_graph=True;self.use_graph_planner=False
            self.tool_frames=list(self.robot_cfg['robot_cfg']['kinematics']['tool_frames']);self.ee_link=self.tool_frames[0]
            self.ik_solver=InverseKinematics(self._build_ik_cfg())
            assert list(self.ik_solver.joint_names)==self.cspace_joint_names,'B601 IK joint order changed'
            self._default_tool_pose_criteria={f:ToolPoseCriteria(device_cfg=self.device_cfg) for f in self.tool_frames}
        def _unsupported(self,*args,**kwargs):
            raise NotImplementedError('B601 adapter supports qualified SDK IK + joint interpolation; full trajectory planner is not initialized')
        def plan_path(self,*args,**kwargs):
            if self._b601_ik_only:return self._unsupported(*args,**kwargs)
            return super().plan_path(*args,**kwargs)
        def plan_joint(self,*args,**kwargs):
            if self._b601_ik_only:return self._unsupported(*args,**kwargs)
            return super().plan_joint(*args,**kwargs)
        def plan_batch(self,*args,**kwargs):
            if self._b601_ik_only:return self._unsupported(*args,**kwargs)
            return super().plan_batch(*args,**kwargs)
    rm.CuroboPlanner=B601IKPlanner

"""GPU numeric qualification of the explicit fixed-base support-pair adapter.
No Kit, object actuation, perception model, or LLM. The launcher holds GPU flock.
"""
from pathlib import Path
import argparse,copy,json,os,sys,traceback
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'),str(ROOT/'work'),str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo')]
from diagnose import save

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    from isaac_storage import require_data_path
    run=require_data_path(args.run)
    from bootstrap import bind_process_paths
    bind_process_paths(run/'runtime')
    result={'host_only':True,'llm_called':False,'Kit_started':False,'models_loaded':False};code=1
    try:
        import torch,yaml
        import curobo._src.runtime as cr
        cr.cache_dir=str(run/'runtime/cache/curobo');Path(cr.cache_dir).mkdir(parents=True,exist_ok=True)
        import planning_support as support
        support.install()
        from env.planner_manager.curobo_planner import CuroboPlanner
        from curobo.inverse_kinematics import InverseKinematics,InverseKinematicsCfg
        from curobo.types import DeviceCfg
        from curobo.collision_checking import RobotCollisionChecker,RobotCollisionCheckerCfg
        from curobo._src.cost.cost_scene_collision import SceneCollisionCost
        from curobo._src.geom.types import Cuboid
        from dataclasses import replace
        planner=CuroboPlanner.__new__(CuroboPlanner)
        planner.active_joints_name=[f'joint{i}' for i in range(1,7)];planner.all_joints=planner.active_joints_name
        source=yaml.safe_load((ROOT/'work/ora-b601-pickup/robot/curobo.yml').read_text())
        planner.robot_cfg,planner.scene_model=planner._build_robot_and_scene_cfg(source,0.)
        planner.device_cfg=DeviceCfg();planner.frame_bias=source['planner']['frame_bias']
        c=planner.robot_cfg['robot_cfg']['kinematics']['cspace'];planner.cspace_joint_names=c['joint_names']
        import numpy as np
        planner.cspace_retract_config=np.asarray(c['default_joint_position'],dtype=np.float32)
        planner._active_to_cspace_idx=[planner.cspace_joint_names.index(n) for n in planner.active_joints_name]
        planner.ee_link='gripper_end';planner.tool_frames=['gripper_end']
        config=InverseKinematicsCfg.create(robot=planner.robot_cfg,scene_model=planner.scene_model,
            device_cfg=planner.device_cfg,num_seeds=32,seed_solver_num_seeds=32,
            position_tolerance=.001,orientation_tolerance=.005,self_collision_check=True,
            use_cuda_graph=True,max_batch_size=1,multi_env=False,max_goalset=1)
        planner.ik_solver=InverseKinematics(config)
        js=planner._build_joint_state([0.,-1.,-1.2,0.,0.,0.])
        state=planner.ik_solver.compute_kinematics(js)
        untouched=state.robot_spheres.clone()
        descriptor=state.robot_collision_geometry
        index=descriptor._stack_fixed_base_index
        indices=(descriptor.link_sphere_idx_map==index)
        result['base_spheres']=int(indices.sum().item());result['total_spheres']=int(indices.numel())
        assert result['base_spheres']==len(source['robot_cfg']['kinematics']['collision_spheres']['base_link'])
        cfg=RobotCollisionCheckerCfg.load_from_config(robot_config=planner.robot_cfg,scene_model=planner.scene_model,
            device_cfg=planner.device_cfg,collision_activation_distance=0.,n_meshes=1,n_cuboids=1)
        checker=RobotCollisionChecker(cfg);checker.setup_batch_tensors(1,1)
        world=checker.collision_cost
        raw=SceneCollisionCost(copy.copy(world.config));raw.setup_batch_tensors(1,1)
        def maximum(value):return float(value.detach().max().cpu().item())
        original=maximum(support.RAW_FORWARD(raw,state))
        allowed=maximum(world.forward(state))
        self_before=checker.self_collision_cost.forward(state.robot_spheres).detach().clone()
        # Synthetic collision query only: force one moving-finger sphere through
        # the table to prove moving-link world collision was not disabled.
        params=planner.ik_solver.kinematics.config.kinematics_config
        result['kinematic_links']=params.link_name_to_idx_map
        finger_name='gripper_left' if 'gripper_left' in params.link_name_to_idx_map else 'link6'
        finger=params.link_name_to_idx_map[finger_name]
        result['synthetic_negative_control_link']=finger_name
        pick=int(torch.nonzero(descriptor.link_sphere_idx_map==finger)[0].item())
        virtual=state.robot_spheres.clone();virtual[...,pick,0:3]=torch.tensor([0.,0.,-.01],device=virtual.device)
        virtual[...,pick,3]=.02
        moving=maximum(world.forward(replace(state,robot_spheres=virtual)))
        restored=maximum(world.forward(state))
        self_after=checker.self_collision_cost.forward(state.robot_spheres).detach().clone()
        unchanged=bool(torch.equal(untouched,state.robot_spheres) and torch.equal(self_before,self_after))
        result['collision_controls']={'unfiltered_home_cost':original,'support_pair_home_cost':allowed,
            'synthetic_moving_finger_penetration_cost':moving,'restored_home_cost':restored,
            'original_state_and_self_collision_unchanged':unchanged,'synthetic_query_not_physical_contact':True}
        assert original>0 and allowed<1e-6 and moving>0 and restored<1e-6 and unchanged
        # Independent robot-self negative control; no physical action.
        rng=np.random.default_rng(20261029);self_negative=0.
        limits=np.array([[-2.8,2.8],[-3.14,0.],[-3.14,0.],[-1.79,1.69],[-1.57,1.57],[-3.14,3.14]])
        for _ in range(64):
            q=rng.uniform(limits[:,0],limits[:,1])
            synthetic=planner.ik_solver.compute_kinematics(planner._build_joint_state(q))
            self_negative=max(self_negative,maximum(checker.self_collision_cost.forward(synthetic.robot_spheres)))
            if self_negative>0:break
        assert self_negative>0
        result['synthetic_self_collision_negative_cost']=self_negative
        # Additional obstacles must be rejected, rather than silently inheriting
        # the one intentional base/table pair exception.
        model=world.config.scene_collision_checker.scene_model
        extra=Cuboid(name='negative_control',pose=[0,0,0,1,0,0,0],dims=[.1,.1,.1])
        model.objects.append(extra);rejected=False
        try:world.forward(state)
        except RuntimeError:rejected=True
        finally:model.objects.pop()
        assert rejected;result['additional_obstacle_fails_closed']=True
        pose=state.tool_poses.to_dict()['gripper_end']
        position=pose.position.detach().cpu().numpy().reshape(-1,3)[0]
        quaternion=pose.quaternion.detach().cpu().numpy().reshape(-1,4)[0]
        rows=[]
        for dz in (0.,.02):
            target=position.copy();target[2]+=dz
            out=planner.ik_solver.solve_pose(goal_tool_poses=planner._build_goal_pose(target,quaternion),current_state=js,return_seeds=32)
            rows.append({'dz_m':dz,'successful_seeds':int(out.success.sum().item()),'feasible_seeds':int(out.feasible.sum().item())})
        result['IK']=rows;assert all(row['successful_seeds']>0 for row in rows)
        result['passed']=True;code=0
    except BaseException:
        result.update(passed=False,error=traceback.format_exc());traceback.print_exc()
    save(run/'planning-qualification.json',result);print(json.dumps(result,indent=2),flush=True)
    return code

if __name__=='__main__':raise SystemExit(main())

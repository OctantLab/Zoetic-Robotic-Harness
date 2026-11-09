"""Task-local feedback tracking, strict arrival and evaluator-free execution.

Uses only robot encoders, velocities and frozen robot geometry online. The
existing fixed support proxy is a host guard; contact identities and reward
values never determine motion. This is sampled protection, not continuous
collision certification or an object/held-payload planner.
"""
from copy import deepcopy
import math
import types
import numpy as np

DT=.04
SPEED=.20
ACCELERATION=.40
TRACKING_LIMIT=.008
POSITION_TOL=.003
ROTATION_TOL=.015
JOINT_TOL=.004
SPEED_TOL=.025
SETTLE_TICKS=3
_installed=False


def advance_reference(alpha,rate,span,error):
    """A bounded trapezoid with braking before the endpoint and smooth gating."""
    if span<1e-12:return 1.,0.
    remaining=max(0.,(1.-alpha)*span)
    desired=0. if error>=TRACKING_LIMIT else min(SPEED,math.sqrt(2*ACCELERATION*remaining))
    rate=float(np.clip(desired,max(0.,rate-ACCELERATION*DT),rate+ACCELERATION*DT))
    step=min(remaining,rate*DT)
    return min(1.,alpha+step/span),step/DT


def strict_pose(target,measured):
    from ora.environment.backends.robodojo.common import pose_error
    p,r=pose_error(target,measured)
    return p<=POSITION_TOL and r<=ROTATION_TOL


def install():
    global _installed
    if _installed:return
    _installed=True
    from task_capture import install as install_capture
    install_capture()
    from ora.environment.backends.robodojo import common,session,sparse_motion,recovery,motion_stall,staged_contact
    for module in (common,session,sparse_motion,recovery,motion_stall,staged_contact):
        module.pose_reached=strict_pose
    recovery.JOINT_ARRIVAL_RAD=.012
    motion_stall.drive_until_settled=drive_until_settled
    # The generic X5 lift/translate staging can ask B601 for poses above its
    # reachable envelope. Use the exact requested endpoint and explicitly
    # advertise a sampled joint route; do not invent a Cartesian lift promise.
    sparse_motion.free_space_segments=lambda session,before,targets:[('tracked_free_space',targets)]
    from ora.environment.backends.robodojo import ik
    original_screen=ik.path_screen
    def path_screen(session,arm,**kwargs):
        original,other=original_screen(session,arm,**kwargs)
        def check(first,last):
            result=original(first,last)
            if result['status']!='clear':return result
            states={a:np.asarray(v['arm_joint_qpos']) for a,v in session._proprioception()['end_effectors'].items()}
            first,last=np.asarray(first),np.asarray(last)
            span=float(np.max(np.abs(last-first)))
            for fraction in np.linspace(0,1,max(2,math.ceil(span/.02)+1)):
                states[arm]=first+fraction*(last-first)
                # Self/inter-arm remain the original candidate checks above;
                # this additional predicate is the corrected support proxy.
                screen=ik.inter_arm_screen(session);c,r,links=screen._world(arm,states[arm])
                moving=np.array([x!='base_link' for x in links])
                gap=float(np.min(c[moving,2]-r[moving]-table_top(session,arm)))
                if gap<0:return {**result,'status':'blocked','support_proxy_refused':True}
            return result
        return check,other
    ik.path_screen=path_screen


def table_top(session,arm):
    robot=session.robots[arm]
    table=session.environment.robot_manager.ik_solver[robot.robot_name].scene_model['cuboid']['table']
    return float(robot.entity_origin_pose[2]+table['pose'][2]+table['dims'][2]/2)


def sdk_velocity(session,arm):
    from ora.environment.backends.robodojo.common import array
    manager=session.environment.robot_manager;robot=session.robots[arm]
    art=manager.robot_key[manager.robot_list.index(robot)]
    return array(art.data.joint_vel[0])[robot.arm_joint_indices].copy()


def velocity(session,arm):
    measured=getattr(session.environment,'b601_encoder_velocity',{})
    return measured[arm] if arm in measured else sdk_velocity(session,arm)


def joint_positions(session,arm):
    from ora.environment.backends.robodojo.common import array
    manager=session.environment.robot_manager;robot=session.robots[arm]
    art=manager.robot_key[manager.robot_list.index(robot)]
    actual=array(art.root_physx_view.get_dof_positions())[0][robot.arm_joint_indices].copy()
    cached=array(art.data.joint_pos[0])[robot.arm_joint_indices]
    if np.max(np.abs(actual-cached))>1e-6:raise RuntimeError('robot encoder cache is stale')
    return actual


def guard(session,states):
    """Own geometry only plus the explicit original support proxy."""
    from ora.environment.backends.robodojo.ik import inter_arm_screen
    screen=inter_arm_screen(session)
    result={}
    for arm,q in states.items():
        self_gap,pair=session._self_collision_models[arm].clearance(q)
        c,r,links=screen._world(arm,q)
        # Fixed-base/table support is the sole exception; all moving spheres
        # remain checked. The plane conservatively extends the finite table.
        moving=np.array([link!='base_link' for link in links])
        table_gap=float(np.min(c[moving,2]-r[moving]-table_top(session,arm)))
        result[arm]={'self_gap_m':self_gap,'self_pair':pair,'support_gap_m':table_gap}
    inter_gap,pair=screen.clearance(states)
    result['inter_arm']={'gap_m':inter_gap,'pair':pair}
    result['clear']=all(v['self_gap_m']>0 and v['support_gap_m']>=0 for a,v in result.items() if a!='inter_arm') and inter_gap>=.005
    return result


def drive_until_settled(execution,*,segment,joint_targets,arrived,budget):
    from ora.environment.backends.robodojo.motion_stall import NativeActionStallMonitor
    session=execution.session
    state=session._proprioception()['end_effectors']
    starts={a:np.asarray(state[a]['arm_joint_qpos'],float) for a in joint_targets}
    goals={a:np.asarray(q,float) for a,q in joint_targets.items()}
    from ora.environment.backends.robodojo.ik import articulation_limits
    limits={a:np.asarray(articulation_limits(session,a)) for a in goals}
    span=max(float(np.max(np.abs(goals[a]-starts[a]))) for a in goals)
    # Timing follows bounded velocity plus feedback/settling allowance. The
    # episode's separate step limit is retained and can still terminate it.
    budget=min(500,max(30,math.ceil((span/SPEED+2*SPEED/ACCELERATION)/DT)+100))
    execution.budget=max(execution.budget,execution.used+budget)
    monitor=NativeActionStallMonitor(starts,goals,budget=budget)
    alpha=0.;rate=0.;stable=0;used=0;reason=None;rows=[]
    reference={a:q.copy() for a,q in starts.items()}
    bias={a:np.clip(np.asarray(execution.command_before[execution.arm_key(a)]['position'])-q,-.03,.03) for a,q in starts.items()}
    # The unchanged implicit drives have zero velocity targets. Position-only
    # ramps therefore lag by approximately D/K times reference velocity. Add
    # that bounded feedforward from the actual robot's read-back gains, instead
    # of integrating transient lag as if it were static gravity error.
    ratios={}
    from ora.environment.backends.robodojo.common import array
    manager=session.environment.robot_manager
    for a in goals:
        robot=session.robots[a];art=manager.robot_key[manager.robot_list.index(robot)]
        stiffness=array(art.data.joint_stiffness[0])[robot.arm_joint_indices]
        damping=array(art.data.joint_damping[0])[robot.arm_joint_indices]
        if np.any(stiffness<=0) or np.any(damping<0):raise RuntimeError('invalid measured drive gains')
        ratios[a]=damping/stiffness
    initial_all={a:np.asarray(v['arm_joint_qpos'],float) for a,v in state.items()}
    # Preflight the *whole* synchronized path, including the support surface.
    for t in np.linspace(0,1,max(2,math.ceil(span/.01)+1)):
        q={**initial_all,**{a:starts[a]+t*(goals[a]-starts[a]) for a in goals}}
        evidence=guard(session,q)
        if not evidence['clear']:
            reason='sampled_path_guard';rows.append({'phase':'preflight','fraction':float(t),'guard':evidence});break
    while reason is None and used<budget and not session.is_terminal:
        current=session._proprioception()['end_effectors']
        q={a:np.asarray(v['arm_joint_qpos'],float) for a,v in current.items()}
        qd={a:velocity(session,a) for a in q}
        measured=guard(session,q)
        predicted=guard(session,{a:q[a]+np.clip(qd[a]*.08,-.025,.025) for a in q})
        if not measured['clear'] or not predicted['clear']:
            reason='measured_or_braking_guard';rows.append({'phase':'runtime','guard':measured,'prediction':predicted});break
        error=max(float(np.max(np.abs(reference[a]-q[a]))) for a in goals)
        alpha,rate=advance_reference(alpha,rate,span,error)
        reference={a:starts[a]+alpha*(goals[a]-starts[a]) for a in goals}
        control={};feedforward={}
        for a in goals:
            # Integrate only at the final hold. Accumulating trajectory lag as
            # gravity compensation winds up the bias and overshoots a stopped
            # reference, repeatedly tripping the tracking gate. Keep the prior
            # static compensation during transit; feedback still gates progress.
            if alpha>=1:
                bias[a]=np.clip(bias[a]+.8*DT*(reference[a]-q[a]),-.03,.03)
            feedforward[a]=np.clip(ratios[a]*(goals[a]-starts[a])*rate/max(span,1e-12),-.015,.015)
            command=np.clip(reference[a]+feedforward[a]+bias[a],limits[a][:,0],limits[a][:,1])
            control[execution.arm_key(a)]={'position':command.tolist()}
        n=session._run_native_control(action_id=str(execution.action['action_id']),control=control,
            held_targets=execution.held_targets,journal=execution.journal,tracking=execution.tracking,
            segment=segment,reached=lambda _:True,budget=1)
        used+=n;execution.used+=n
        current=session._proprioception()['end_effectors']
        monitor.sample({a:current[a]['arm_joint_qpos'] for a in goals})
        residual={a:float(np.max(np.abs(goals[a]-current[a]['arm_joint_qpos']))) for a in goals}
        speeds={a:max(float(np.max(np.abs(velocity(session,a)))),
                      max((sample[a] for sample in session.environment.b601_step_speeds),default=0.)) for a in goals}
        reached=alpha>=1 and all(arrived[a](current[a]) and residual[a]<=JOINT_TOL and speeds[a]<=SPEED_TOL for a in goals)
        stable=stable+1 if reached else 0
        rows.append({'tick':used,'path_fraction':alpha,'reference_speed_rad_s':rate,'tracking_error_rad':error,'joint_residual_rad':residual,
                     'max_joint_speed_rad_s':speeds,'settle_ticks':stable,'guard':measured,
                     'speed_source':'250Hz live PhysX joint-position finite differences; .004s interval',
                     'sdk_reported_speed_rad_s':{a:float(np.max(np.abs(sdk_velocity(session,a)))) for a in goals},
                     'sdk_velocity_difference_rad_s':{a:float(np.max(np.abs(sdk_velocity(session,a)-velocity(session,a)))) for a in goals},
                     'reference':{a:v.tolist() for a,v in reference.items()},'bias':{a:v.tolist() for a,v in bias.items()},
                     'velocity_feedforward_rad':{a:v.tolist() for a,v in feedforward.items()}})
        if stable>=SETTLE_TICKS:break
        if n==0:reason='native_tick_not_executed';break
    success=stable>=SETTLE_TICKS
    current=session._proprioception()['end_effectors']
    if not success:
        reason=reason or ('episode_budget' if session.is_terminal else 'tracking_budget')
        retained=session.environment.robot_manager.control_manager.prev_control[0]
        for a in goals:
            q=monitor.latch(a,current[a]);key=execution.arm_key(a)
            retained[key]={**retained[key],'position':q}
            # Update the actual actuator target as well, without advancing
            # physics; never alter gripper targets on arm failure/cancel.
            manager=session.environment.robot_manager;robot=session.robots[a]
            art=manager.robot_key[manager.robot_list.index(robot)]
            import torch
            art.set_joint_position_target(torch.as_tensor([q],device=art.device),joint_ids=robot.arm_joint_indices)
            art.write_data_to_sim()
    session.tracked_segments.append({'action_id':execution.action['action_id'],'segment':segment,
        'success':success,'reason':reason,'native_ticks':used,'settle_sim_s':stable*DT,'samples':rows})
    from ora.environment.backends.robodojo.common import write_json
    write_json(session.output_root/'tracked-control.json',session.tracked_segments)
    return used,monitor


def native_tick_without_evaluator(env,control):
    """Pinned native actuation/capture cadence, no reward/terminal queries."""
    from ora.environment.backends.robodojo.bridge import EvaluationLifecycle,_fixed_meta_control,RobodojoError
    if env.take_action_cnt[0]>=env.b601_tick_limit:raise RobodojoError('B601 physical execution budget exhausted')
    env.take_action_cnt[0]+=1
    sequence=env.interpolate(control);manager=env.robot_manager.control_manager
    # Native X5 interpolation starts from measured q on every 40ms call. At a
    # stationary gravity-loaded target this repeatedly removes/reapplies the
    # compensating torque and creates a sawtooth. Interpolate the already
    # bounded arm setpoints from the previously applied target instead.
    for robot in env.robot_manager.robot_list:
        key=env.robot_manager.process_name(robot.arm_name)
        if key not in control:continue
        first=np.asarray(manager.prev_control[0][key]['position'],float)
        last=np.asarray(control[key]['position'],float)
        for index,command in enumerate(sequence):
            command[key]['position']=(first+(index+1)/len(sequence)*(last-first)).tolist()
    env.b601_step_speeds=[]
    manager.push([0],[sequence])
    for requested in sequence:
        if (env.b601_session.output_root/'operator-stop.json').exists():raise KeyboardInterrupt('operator requested diagnostic stop')
        positions_before={a:joint_positions(env.b601_session,a) for a in env.b601_session.robots}
        previous=deepcopy(manager.prev_control[0]);commands=manager.pop([0])
        commands[0],resolved=_fixed_meta_control(commands[0],env.robot_manager,previous,requested)
        manager.prev_control[0]=resolved
        super(EvaluationLifecycle,env).step(meta_control_list=commands)
        env.sim_step(render=False)
        env.b601_encoder_velocity={a:(joint_positions(env.b601_session,a)-q)/.004 for a,q in positions_before.items()}
        env.b601_step_speeds.append({a:float(np.max(np.abs(velocity(env.b601_session,a)))) for a in env.b601_session.robots})
        for name,arg in (('execution_capture_callback',None),('controller_trace_callback',deepcopy(manager.prev_control[0]))):
            callback=getattr(env,name,None)
            if callback is not None:
                callback() if arg is None else callback(arg)
    if not manager.get_empty([0]):raise RobodojoError('native control queue did not drain')
    return None


class ControlMixin:
    def restart_round(self,*args,**kwargs):
        self._capture_execution_boundary('terminal')
        return super().restart_round(*args,**kwargs)

    def _bind_reset_state(self):
        if self.environment is not None:self.environment.b601_encoder_velocity={}
        return super()._bind_reset_state()

    def _proprioception(self):
        state=super()._proprioception()
        estimates=getattr(self.environment,'b601_encoder_velocity',{})
        for arm,value in state['end_effectors'].items():
            value['arm_encoder_velocity_rad_s']=estimates[arm].tolist() if arm in estimates else None
            value['encoder_velocity_source']='finite difference of current-run live joint positions at 250Hz; unavailable before a physical step'
            value['sdk_velocity_qualified']=False
        return state

    def bind_tracked_control(self):
        self.tracked_segments=[]
        # This adapted embodiment is explicitly not an official benchmark.
        # Original X5's 400 x 40ms limit is retained as provenance, while the
        # qualified slower robot gets a separately declared physical budget.
        self.environment.b601_tick_limit=15000
        self.environment.b601_session=self
        self.max_sim_steps=150000
        self.source['b601_execution_budget']={'original_task_native_tick_limit':self.environment.step_lim,
            'adapted_native_tick_limit':15000,'max_physics_seconds':600.,'max_segment_seconds':20.,
            'policy_call_limit':40,'new_policy_call_wall_limit_s':3600,'official_benchmark':False,
            'reason':'bounded tracking at manufacturer force limits; original X5 time limit is not a B601 motion qualification'}
        self.environment.native_tick=types.MethodType(native_tick_without_evaluator,self.environment)

    def public_feedback_contract(self):
        result=super().public_feedback_contract()
        # Replace inherited X5/adaptive metadata with the actual tracked
        # controller contract; these descriptions never drive execution.
        result.pop('stall_rule',None)
        result.update(profile='b601-language-tracked-v1',arrival={'position_m':POSITION_TOL,
            'orientation_rad':ROTATION_TOL,'joint_rad':JOINT_TOL,'maximum_joint_speed_rad_s':SPEED_TOL,
            'stable_simulation_seconds':SETTLE_TICKS*DT},reference_speed_rad_s=SPEED,
            reference_acceleration_rad_s2=ACCELERATION,
            tracking_limit_rad=TRACKING_LIMIT,task_evaluator='host_offline_only',
            position_tolerance_m=POSITION_TOL,orientation_tolerance_rad=ROTATION_TOL,
            arm_motion_window={'native_tick_range':[30,500],'simulation_seconds_range':[1.2,20.],
                'formula':'min(500,max(30,ceil((max_joint_delta_rad / 0.20 + 2*0.20/0.40) / 0.04)+100))',
                'scope':'tracked arm segments; gripper and total episode budgets remain separate',
                'nominal_timing_not_calibrated':True},
            stop_conditions=['strict arrival stable for 0.12 simulation seconds',
                'sampled robot/support guard refusal','segment or episode budget exhausted','cancel or no executed native step'],
            maximum_physics_seconds=600.,maximum_segment_seconds=20.,maximum_action_rpc_wall_seconds=600.,
            gravity_compensation='bounded integral updated only during final endpoint hold',
            velocity_feedforward='bounded D/K times reference speed using unchanged measured robot drive gains',
            velocity_source='250Hz measured encoder difference; SDK joint_vel retained separately and not qualified as a physical derivative',
            free_space_route='exact endpoint via velocity-bounded feedback-tracked joint path; no automatic Cartesian lift',
            collision_scope='sampled robot self/inter-arm and support proxy; no full scene, held-object or continuous collision certificate')
        return result

    def _persist_receipt(self,receipt,**kwargs):
        receipt['official_evaluator_queried']=False
        relevant=[s for s in getattr(self,'tracked_segments',[]) if s['action_id']==receipt['action_id']]
        receipt['tracking_verification']=[{k:v for k,v in s.items() if k!='samples'} for s in relevant]
        failed=[s for s in relevant if not s['success']]
        if failed:
            reason=failed[-1]['reason'];preflight=reason=='sampled_path_guard' and receipt['native_actions']==0
            receipt.update(execution_status='plan_rejected' if preflight else 'not_reached',
                failure_stage='plan_validation' if preflight else 'execution',
                failure_code='controller_safety_refusal' if 'guard' in reason else 'strict_tracking_not_verified')
        return super()._persist_receipt(receipt,**kwargs)

"""Host-only ordered-task evaluation and numerical evidence, never policy input."""
import gzip,hashlib,json
from formal_io import save,sha


class PrivateEvaluation:
    def __init__(self,run,session):
        self.run,self.session=run,session;self.active=None;self.errors=[];self.samples=0;self.closed=False
        self.stream=gzip.open(run/'private-object-physics.jsonl.gz','wt',compresslevel=1);self.chain='0'*64
        self.reward=session.environment.reward_manager
        self.original_step=self.reward.step;self.original_get=self.reward.get_reward;self.blocked=0
        def deny(*a,**kw):
            self.blocked+=1;raise RuntimeError('task evaluation is unavailable during online execution')
        self.reward.step=deny;self.reward.get_reward=deny
        original=session.environment.sim_step
        def step(*a,**kw):
            result=original(*a,**kw)
            # Private evidence failures never score, stop, or steer the policy.
            if self.active:
                try:self.take()
                except Exception as exc:
                    if len(self.errors)<30:self.errors.append(repr(exc))
            return result
        session.environment.sim_step=step

    def take(self,force=False):
        if self.active is None:return
        try:self._take()
        except Exception as exc:
            if len(self.errors)<30:self.errors.append(repr(exc))

    def _take(self):
        lm=self.session.environment.scene_manager.layout_manager;blocks=[]
        def arr(v):return v.detach().cpu().numpy().tolist() if hasattr(v,'detach') else list(v)
        for label in ('block_0','block_1','block_2'):
            name=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=name,env_idx=0)
            blocks.append({'label':label,'position_m':arr(p),'quaternion_wxyz':arr(q)})
        row={'physics_step':self.session._clock(),'action_id':self.active,'blocks':blocks,
            'robot':self.session._proprioception(),'previous_sha256':self.chain}
        data=json.dumps(row,sort_keys=True,separators=(',',':'));self.chain=hashlib.sha256(data.encode()).hexdigest()
        self.stream.write(data+'\n');self.samples+=1

    def finish(self):
        self.reward.step=self.original_step;self.reward.get_reward=self.original_get
        fp=self.reward.func_parser;predicates={}
        # Construct the unchanged task predicates using their own defaults.
        for key,spec in (
            ('ordered_stack',self.reward.is_stacked(['block_0','block_1','block_2'],xy_threshold=.0175,in_order=True)),
            ('both_arms_home',self.reward.all_robot_back_to_origin()),
            ('grippers_open',self.reward.is_all_gripper_open(open_threshold=.92))):
            name,args=spec;predicates[key]=float(getattr(fp,name)({**args,'env_idx':0}))
        from ora.environment.backends.robodojo.common import pose_error
        states=self.session._proprioception()['end_effectors'];strict={}
        for arm,value in states.items():
            p,r=pose_error(self.session.home_poses[arm],value['pose_xyz_xyzw'])
            strict[arm]={'position_error_m':p,'rotation_error_rad':r,'passed':p<=.003 and r<=.015}
        result={'phase':'after all policy and action activity','original_predicates':predicates,
            'original_final_condition':bool(predicates['ordered_stack'] and predicates['both_arms_home']),
            'strict_final_home':strict,'online_evaluator_calls_blocked':self.blocked,
            'physical_grasp_and_stable_release':'requires separate evidence review; not inferred from final stack or declaration',
            'intermediate_transition_score_replayed':False,'official_benchmark':False}
        save(self.run/'private-offline-evaluation.json',result);return result

    def close(self):
        if self.closed:return
        self.closed=True;self.stream.close()
        save(self.run/'private-object-recorder-index.json',{'samples':self.samples,'complete':not self.errors,
            'errors':self.errors,'last_chain_sha256':self.chain,'sha256':sha(self.run/'private-object-physics.jsonl.gz'),
            'scope':'250Hz active-action object/robot samples; no idle physical evolution'})

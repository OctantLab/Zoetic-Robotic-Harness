"""Host-only vial task evidence. Never publish truth or scores to the policy."""
import json
from pathlib import Path
import numpy as np

MISSION = ('This is a virtual simulation. Choose either one of the two blue-capped glass vials on the table. '
           'Use either B601-RS arm to grasp that vial and lift the vial itself at least 0.10 metres above its initial resting height. '
           'Verify using RGB-D before and after lifting that the same vial leaves the table, moves with the gripper, and remains stably held. '
           'Keep it held at the lifted height while taking a fresh observation, then finish by returning your evidence summary with no tool calls. '
           'Do not pick the scissors or other clutter. No shaking, transfer or release is requested. '
           'Use the supplied sensor and robot tools freely; object models, hidden coordinates and task success labels are unavailable.')

def extend_vial_lift(base, output_root):
    from production_vials import array
    class VialLift(base):
        def reset(self,*args,**kwargs):
            self._vial_trace=None
            result=super().reset(*args,**kwargs)
            self._vial_initial=[array(b.get_world_pose()[0]).tolist() for b in self.production_vials]
            self._vial_trace=(Path(output_root)/'private-vial-motion.jsonl').open('x')
            self._record_vials()
            return result

        def _record_vials(self):
            if self._vial_trace is None:return
            poses=[{'position':array(b.get_world_pose()[0]).tolist(),
                    'orientation_wxyz':array(b.get_world_pose()[1]).tolist(),
                    'velocity':array(b.get_linear_velocity()).tolist()} for b in self.production_vials]
            ee={r.arm_name.split('_')[0]:array(self.robot_manager.get_real_endpose(r,env_idx_list=[0],is_relative=False)[0]).tolist()
                for r in self.robot_manager.robot_list if r.type=='target'}
            step=int(self.sim.sim.current_time_step_index)
            self._vial_trace.write(json.dumps({'step':step,'sim_seconds':step*.004,
                'action_id':getattr(self,'vial_action_id',None),'vials':poses,'end_effectors_xyz_wxyz':ee})+'\n')
            if step%64==0:self._vial_trace.flush()

        def sim_step(self,*args,**kwargs):
            result=super().sim_step(*args,**kwargs)
            if getattr(self,'_vial_trace',None) is not None:self._record_vials()
            return result

        def advance_official_terminal(self):
            # Preserve native execution limits/fault handling, but the old
            # scissors reward must neither stop nor grade this different task.
            if self._official_terminal is not None:return dict(self._official_terminal)
            if self.take_action_cnt[0]>=self.step_lim or not self.success[0]:
                self.end_flag[0]=True
                self._official_terminal={'official_success':False,'native_actions':self.take_action_cnt[0]}
                return dict(self._official_terminal)
            return None
    return VialLift

def analyze(run):
    """Height evidence only. Stable grasp still requires visual review."""
    run=Path(run)
    path=run/'private-vial-motion.jsonl'
    if not path.exists():return {'available':False,'verified_task_success':None}
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:return {'available':False,'verified_task_success':None}
    result=[]
    for i in range(2):
        z0=rows[0]['vials'][i]['position'][2]
        heights=[r['vials'][i]['position'][2]-z0 for r in rows]
        longest=0.;start=None
        for r,h in zip(rows,heights):
            if h>=.10:
                if start is None:start=r['sim_seconds']
                longest=max(longest,r['sim_seconds']-start)
            else:start=None
        result.append({'vial_index':i+1,'maximum_origin_height_gain_m':max(heights),
            'final_origin_height_gain_m':heights[-1],'longest_above_10cm_seconds':longest,
            'height_10cm_reached':max(heights)>=.10})
    return {'available':True,'samples':len(rows),'vials':result,
        'any_height_10cm_reached':any(v['height_10cm_reached'] for v in result),
        'verified_task_success':None,'needs_visual_grasp_review':True,
        'limitations':['Height uses rigid-body origin; not a lowest-surface clearance measurement.',
                      'Height alone does not prove gripping, following or stability. No complete contact penetration monitoring.'],
        'evaluated_after_policy_finished':True,'never_fed_to_policy':True}

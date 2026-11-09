"""Fit learned grasp heights to B601 jaw geometry using current public RGB-D.

Produces newly identified proposals before ORA compilation/IK. Never edits a
committed candidate or relaxes the execution clearance check.
"""
from copy import deepcopy
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ora.agent.tools import grasp
from ora.agent.tools.x5_topdown import support_plane_z
from grasp_clearance_gate import check_poses,MARGIN_M


class ClearanceProposer:
    backend_id='contact_graspnet_plus_b601_rgbd_clearance_v1'
    backend_version='2'
    def __init__(self,original,geometries):self.original,self.geometries=original,geometries
    def require_ready(self):return self.original.require_ready()
    def configuration(self):
        return {'original_id':self.original.backend_id,'original_configuration':dict(self.original.configuration()),
                'adjustment':'public horizontal support + full B601 jaw stroke + fixed camera envelope',
                'maximum_vertical_adjustment_m':.02,'clearance_m':MARGIN_M,'target_top_margin_m':.010,
                'orientation_members':'both jaw-symmetric orientations; execution gate still applies after IK selection'}
    def propose(self,**kwargs):
        proposed,diagnostics=self.original.propose(**kwargs)
        compiler=kwargs['compiler_identity'];T=np.asarray(kwargs['camera_to_world'])
        def world(points):return np.asarray(points)@T[:3,:3].T+T[:3,3]
        target=world(kwargs['target_points_camera_m']);scene=world(kwargs['scene_points_camera_m'])
        support=support_plane_z(target,scene)
        if support is None:return proposed,diagnostics
        geometry=self.geometries[compiler['arm']];out=[];adjustments=[]
        top=float(np.percentile(target[:,2],95))
        for original in proposed:
            candidate=deepcopy(original)
            compiled=grasp._compiled_grasp_geometry(candidate,compiler_identity=compiler)
            # B601 maps approach/jaw/lateral to controlled-frame X/Y/Z.
            rot=np.column_stack([compiled['x_axis'],compiled['jaw_axis'],np.cross(compiled['x_axis'],compiled['jaw_axis'])])
            baseline_z=compiled['grip_site'][2] + rot[2,0]*compiler['controlled_point_to_contact_baseline_m']
            members=[]
            for variant,sign in (('exact',1),('jaw_flip',-1)):
                orientation=rot@np.diag([1,sign,sign])
                pose=[*compiled['grip_site'],*Rotation.from_matrix(orientation).as_quat()]
                row=check_poses({'contact':pose},geometry,{'z_m':support})['checks'][0]
                needed=max(0.,MARGIN_M+.003-min(row['finger_clearance_m'],row['sensor_clearance_m']))
                if needed<=.02 and baseline_z+needed<=top-.010:
                    members.append((needed,variant,sign))
            # Robot fingers and camera housing are not roll-symmetric even
            # when the grasp contact itself admits a 180-degree jaw symmetry.
            # Choose the feasible low-shift member, then let ordinary IK and
            # the unchanged execution gate recheck the published final pose.
            if members:shift,variant,sign=min(members,key=lambda x:(x[0],x[1]!='exact'))
            else:
                pose=[*compiled['grip_site'],*Rotation.from_matrix(rot).as_quat()]
                row=check_poses({'contact':pose},geometry,{'z_m':support})['checks'][0]
                shift=max(0.,MARGIN_M+.003-min(row['finger_clearance_m'],row['sensor_clearance_m']))
                variant,sign='exact',1
            applied=bool(members) and (shift>0 or sign==-1)
            if applied:
                candidate['jaw_world']=(np.asarray(candidate['jaw_world'])*sign).tolist()
                for key in ('source_gripper_origin_xyz_m','source_pregrasp_origin_xyz_m',
                            'grasp_center_xyz_m','pregrasp_center_xyz_m'):
                    if key in candidate:
                        candidate[key]=list(candidate[key]);candidate[key][2]+=shift
                candidate['candidate_id']='grasp-'+hashlib.sha256(json.dumps({'parent':original['candidate_id'],
                    'height_shift_m':shift,'support_m':support,'orientation_variant':variant,
                    'adapter':self.backend_id,'version':self.backend_version},sort_keys=True).encode()).hexdigest()[:24]
            adjustments.append({'source_candidate_id':original['candidate_id'],'candidate_id':candidate['candidate_id'],
                'support_z_estimate_m':support,'required_shift_m':shift,'applied_shift_m':shift if applied else 0.,
                'orientation_variant':variant,
                'scope':'proposal only; compiler, IK and execution gate still apply'})
            out.append(candidate)
        return out,{**diagnostics,'b601_support_clearance_proposals':adjustments}

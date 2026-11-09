"""Bounded approach diversity from current RGB-D and manufacturer jaw geometry.

No layout, historical target or joint solution is used. Every returned pose is
still subject to the shared compiler, SDK IK and unchanged collision gates.
"""
from copy import deepcopy
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ora.agent.tools.grasp import AlohaHybridGraspProposer


def tilted_candidates(candidates, *, compiler, target_points_world, bounds):
    if compiler.get('embodiment_descriptor_id')!='b601_rs_manufacturer_v1':
        raise ValueError('bounded approaches require the B601 manufacturer descriptor')
    points=np.asarray(target_points_world,float)
    if points.ndim!=2 or points.shape[1]!=3:raise ValueError('target points must be Nx3')
    points=points[np.isfinite(points).all(axis=1)]
    if len(points)<16:raise ValueError('insufficient finite target points')
    top=float(np.percentile(points[:,2],95))
    offset=float(compiler['controlled_point_to_contact_baseline_m'])
    standoff=float(compiler['public_rgbd_topdown_profile']['pregrasp_standoff_m'])
    result=[]
    for parent in candidates:
        if parent.get('pose_convention')!='pca_topdown_parallel_jaw_center_v1':continue
        approach=np.asarray(parent['approach_world'],float)
        jaw=np.asarray(parent['jaw_world'],float);jaw/=np.linalg.norm(jaw)
        baseline=np.asarray(parent['grasp_center_xyz_m'],float)+approach*offset
        # Symmetric generic angle/height grid. The depth ceiling preserves at
        # least 10 mm of observed material above the nominal contact baseline.
        for angle in (-30.,-15.,15.,30.):
            direction=Rotation.from_rotvec(jaw*np.deg2rad(angle)).apply(approach)
            for lift in (0.,.005,.010):
                contact=baseline+np.array([0.,0.,lift])
                if contact[2]>top-.010:continue
                center=contact-direction*offset;pre=center-direction*standoff
                if any(not bounds[axis][0]<=p[i]<=bounds[axis][1]
                       for p in (center,pre) for i,axis in enumerate(('x','y','z'))):continue
                identity={'parent':parent['candidate_id'],'tilt_deg':angle,'lift_m':lift,
                          'compiler':compiler['id'],'family':'b601_rgbd_bounded_approach_v1'}
                candidate=deepcopy(parent)
                candidate.update(candidate_id='grasp-'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24],
                    grasp_center_xyz_m=center.tolist(),pregrasp_center_xyz_m=pre.tolist(),
                    approach_world=direction.tolist(),jaw_world=jaw.tolist(),
                    backend_score=float(parent['backend_score'])-.001*abs(angle)-lift,
                    execution_ready=False)
                if 'topdown_height' in candidate:
                    candidate['topdown_height']['contact_centre_z_m']=float(contact[2])
                result.append(candidate)
    return result


class B601ApproachProposer(AlohaHybridGraspProposer):
    def configuration(self):
        return {**super().configuration(),
            'selection':'original geometric, bounded geometric variants, learned fill; all require shared IK',
            'tilts_about_observed_jaw_deg':[-30.,-15.,15.,30.],
            'baseline_lifts_m':[0.,.005,.010], 'minimum_observed_top_overlap_m':.010,
            'historical_targets_or_joint_solutions':False}

    def propose(self,**kwargs):
        original,diagnostics=super().propose(**kwargs)
        geometric=[c for c in original if c.get('pose_convention')=='pca_topdown_parallel_jaw_center_v1']
        learned=[c for c in original if c.get('pose_convention')!='pca_topdown_parallel_jaw_center_v1']
        transform=np.asarray(kwargs['camera_to_world'],float)
        world=np.asarray(kwargs['target_points_camera_m'],float)@transform[:3,:3].T+transform[:3,3]
        variants=tilted_candidates(geometric,compiler=kwargs['compiler_identity'],
            target_points_world=world,bounds=kwargs['workspace_bounds_m'])
        selected=(geometric+variants+learned)[:kwargs['max_candidates']]
        for rank,candidate in enumerate(selected):candidate['rank']=rank
        diagnostics=deepcopy(diagnostics)
        diagnostics['returned_candidate_count']=len(selected)
        diagnostics['candidate_family_counts']['public_rgbd_topdown_available']=len(geometric)+len(variants)
        diagnostics['candidate_family_counts']['selected']=len(selected)
        diagnostics['public_rgbd_topdown']['warning']='Includes bounded tilts and height alternatives from this observation; no IK, collision or grasp-success claim.'
        return selected,diagnostics

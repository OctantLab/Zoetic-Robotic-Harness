"""Sensor-only oblique variants around the same estimated jaw contact centre.

The base family's contact point comes from the current RGB-D. Orientation and a
bounded upward contact shift are sampled; every result still goes through the
ordinary compiler, whole-pool robot IK, support clearance and execution gate.
No scene, seed or trajectory.

With the arm's own mounting origin (robot state, not scene data) the tilt is
taken only away from that arm's base: on the B601 a block in front of the
shoulder at base height folds link6 into link3 when approached vertically and
has no IK toward the base. Contact shifts keep the pad centre below the robust
visible top of the target cloud.
"""
from copy import deepcopy
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation


class ObliqueTopDownProposer:
    backend_id='public_rgbd_pca_oblique_parallel_jaw'
    backend_version='v2'
    #: Without a base origin: symmetric tilts about the jaw axis (v1 family).
    ANGLES=(15.,-15.,30.,-30.,45.,-45.)
    #: With a base origin: magnitudes tilted away from the arm base, preferred
    #: first (at equal raise a smaller tilt keeps more fingertip-table clearance).
    AWAY_ANGLES=(30.,35.,40.,45.)
    #: Requested upward contact shifts, largest first. Each is clipped to the
    #: top margin; the unshifted support-aware height leaves the open fingers
    #: inside the table margin when tilted, so it is not repeated here.
    RAISES_M=(.012,.009,.006)
    #: The shifted pad centre stays at least this far below the robust top.
    TOP_MARGIN_M=.003
    FLAT_RAISES_M=(.004,0.)
    SURFACE_PERCENTILE=95.

    def __init__(self,base,base_origin=None):
        self.base=base
        #: arm -> mounting origin xyz in the candidate frame, or None.
        self.base_origin=base_origin

    def configuration(self):
        return {**self.base.configuration(),'proposal_family':'current_rgbd_pca_with_oblique_approaches',
                'tilts_about_jaw_deg':[0.,*self.ANGLES],'away_from_base_tilts_deg':list(self.AWAY_ANGLES),
                'contact_raises_m':list(self.RAISES_M),'raise_clip':'min(requested, robust_top - top_margin - pad_centre)','top_margin_m':self.TOP_MARGIN_M,
                'tilt_direction':'away from the arm mounting origin when available',
                'contact_centre':'same sensor-estimated contact centre; manufacturer controlled-point offset',
                'admission':'ordinary compiler, whole-pool IK and unchanged support/execution gates'}

    @staticmethod
    def _variant(original,offset,angle,raise_m,family,version):
        axis=np.asarray(original['jaw_world'],dtype=float);axis=axis/np.linalg.norm(axis)
        approach=np.asarray(original['approach_world'],dtype=float);approach=approach/np.linalg.norm(approach)
        pivot=np.asarray(original['grasp_center_xyz_m'])+offset*approach
        distance=float(np.linalg.norm(np.asarray(original['grasp_center_xyz_m'])-
                                      np.asarray(original['pregrasp_center_xyz_m'])))
        new_approach=Rotation.from_rotvec(axis*np.deg2rad(angle)).apply(approach)
        lift=np.array([0.,0.,raise_m])
        contact=pivot-offset*new_approach+lift
        pregrasp=contact-distance*new_approach
        c=deepcopy(original)
        c.update(grasp_center_xyz_m=contact.tolist(),pregrasp_center_xyz_m=pregrasp.tolist(),
                 approach_world=new_approach.tolist(),jaw_world=axis.tolist())
        identity={'parent':original['candidate_id'],'tilt_about_jaw_deg':angle,'family':family,'version':version}
        if raise_m:identity['contact_raise_m']=raise_m
        c['candidate_id']='grasp-'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
        return c,pivot+lift

    @classmethod
    def expand(cls,base,compiler,bounds,limit,base_origin=None,top_z=None):
        offset=float(compiler['controlled_point_to_contact_baseline_m'])
        def inside(c):
            return all(bounds[k][0]<=float(p[i])<=bounds[k][1]
                       for p in (c['grasp_center_xyz_m'],c['pregrasp_center_xyz_m']) for i,k in enumerate(('x','y','z')))
        if base_origin is None:
            result=[deepcopy(c) for c in base]
            for angle in cls.ANGLES:
                for original in base:
                    c,_=cls._variant(original,offset,angle,0.,cls.backend_id,'v1')
                    if not inside(c):continue
                    c['source_index']=len(result);result.append(c)
        else:
            origin=np.asarray(base_origin,dtype=float)
            ranked=[]
            for index,original in enumerate(base):
                outward=np.asarray(original['grasp_center_xyz_m'],dtype=float)[:2]-origin[:2]
                if np.linalg.norm(outward)<1e-6:continue
                outward=np.array([*outward/np.linalg.norm(outward),0.])
                axis=np.asarray(original['jaw_world'],dtype=float);axis=axis/np.linalg.norm(axis)
                approach=np.asarray(original['approach_world'],dtype=float);approach=approach/np.linalg.norm(approach)
                # A positive rotation about the jaw moves the approach along jaw x approach.
                swing=np.cross(axis,approach);swing[2]=0.
                alignment=float(swing@outward)
                if abs(alignment)<.5:continue  # jaw nearly along the outward line: tilting is sideways
                ranked.append((-abs(alignment),index,original,1. if alignment>0 else -1.))
            ranked.sort(key=lambda x:(x[0],x[1]))
            result=[]
            for angle in cls.AWAY_ANGLES:
                for _,_,original,sign in ranked:
                    if top_z is None:break
                    approach=np.asarray(original['approach_world'],dtype=float);approach=approach/np.linalg.norm(approach)
                    pivot_z=float(original['grasp_center_xyz_m'][2]+offset*approach[2])
                    allowed=top_z-cls.TOP_MARGIN_M-pivot_z
                    raises=sorted({round(min(r,allowed),4) for r in cls.RAISES_M if min(r,allowed)>0},reverse=True)
                    # Flat items (cards, rings, coins) leave no room to raise the
                    # contact; keep the unraised tilt so oblique approaches exist.
                    # A small fixed raise offsets the lower tilted fingertip
                    # dipping below the contact centre; the support-clearance
                    # gate still screens every candidate before execution.
                    if not raises:raises=list(cls.FLAT_RAISES_M)
                    for raise_m in raises:
                        c,pad=cls._variant(original,offset,sign*angle,raise_m,cls.backend_id,cls.backend_version)
                        if (raise_m and raise_m not in cls.FLAT_RAISES_M and pad[2]>top_z-cls.TOP_MARGIN_M+1e-9) or not inside(c):continue
                        c['source_index']=len(result);result.append(c)
            for original in base:
                c=deepcopy(original);c['source_index']=len(result);result.append(c)
        result=result[:limit]
        for rank,c in enumerate(result):c['rank']=rank
        return result

    def propose(self,**kwargs):
        base,diagnostics=self.base.propose(**kwargs)
        compiler=kwargs['compiler_identity']
        if not compiler.get('id','').startswith('contact_graspnet_to_b601_'):
            raise ValueError('oblique candidate family is bound to the B601 compiler')
        origin=None if self.base_origin is None else self.base_origin(compiler['arm'])
        T=np.asarray(kwargs['camera_to_world'],dtype=float)
        target=np.asarray(kwargs['target_points_camera_m'],dtype=float).reshape(-1,3)
        top=float(np.percentile(target@T[:3,:3].T+T[:3,3],self.SURFACE_PERCENTILE,axis=0)[2]) if len(target) else None
        candidates=self.expand(base,compiler,kwargs['workspace_bounds_m'],kwargs['max_candidates'],
                               base_origin=origin,top_z=top)
        diagnostics=deepcopy(diagnostics)
        diagnostics['model']['family']=self.backend_id
        # The public diagnostics schema is closed; the family parameters are in configuration().
        diagnostics['warning']='Sensor-derived geometry candidates include jaw-axis tilts and bounded contact raises; whole-pool IK and execution clearance still required; no grasp success claim.'
        return candidates,diagnostics

"""Allowlisted public summaries of an independent robot sensor bench.

Never exports production evidence, coupon geometry/pose or successful motions.
"""
import math
import re
import numpy as np
SCENARIOS=('empty','single_contact','bilateral_contact','light_touch','lift','slip')
def build_profile(results,provenance):
    summaries=[];coverage={s:False for s in SCENARIOS}
    for r in results:
        rows=r['rows'];hold=[x for x in rows if x['phase']=='hold'][-60:]
        force=np.asarray([x['measured_effort'][-2:] for x in hold]);contact=np.asarray([x['private_contact_force_n'] for x in hold])
        velocity=np.asarray([x['velocity'][-2:] for x in hold]);q=np.asarray([x['q'][-2:] for x in hold])
        if len(hold)!=60 or not all(np.isfinite(a).all() for a in (force,contact,velocity,q)):
            raise ValueError('Incomplete or nonfinite measurements')
        bilateral=np.all(contact>.1,axis=1);unilateral=np.sum(contact>.1,axis=1)==1
        candidate=np.all(abs(force)>=1.,axis=1)&np.all(abs(velocity)<.003,axis=1)
        sustained=np.array([bool(candidate[max(0,i-3):i+1].all() and i>=3) for i in range(len(candidate))])
        s=r['scenario'];verified=False;lifted=False;slipped=False
        if s=='empty':verified=bool((contact<.1).all())
        if s=='single_contact':verified=bool(np.mean(unilateral)>.7)
        if s in ('bilateral_contact','light_touch'):verified=bool(np.mean(bilateral)>.7)
        if s in ('lift','slip'):
            start=np.asarray(hold[-1]['private_coupon_position']);loaded=[x for x in rows if x['phase']=='loaded_hold'][-60:]
            if loaded:
                cp=np.asarray([x['private_coupon_position'] for x in loaded]);tp=np.asarray([x['private_tool_transform'][:3] for x in loaded]);rel=cp-tp
                lifted=bool(np.median(cp[:,2]-start[2])>.015 and np.max(np.linalg.norm(rel-rel.mean(axis=0),axis=1))<.005)
            released=[x for x in rows if x['phase']=='force_reduction'][-60:]
            if released and loaded:
                slipped=bool(np.median([x['private_coupon_position'][2] for x in released])<np.median(cp[:,2])-.01)
            verified=lifted if s=='lift' else lifted and slipped
        coverage[s]|=verified
        summaries.append({'condition':s,'repeat':r['repeat'],'drive_limit_n':r['limit_n'],
            'condition_verified_on_independent_bench':verified,'split':'holdout' if r['repeat']==2 else 'characterization',
            'measured_joint_force_abs_p10_p50_p90_n':np.quantile(abs(force),[.1,.5,.9],axis=0).tolist(),
            'finger_joint_position_mean_m':q.mean(axis=0).tolist(),
            'finger_speed_abs_p90_m_s':np.quantile(abs(velocity),.9,axis=0).tolist(),
            'existing_candidate_rule_positive_fraction':float(sustained.mean()),
            'independent_bilateral_contact_fraction':float(bilateral.mean()),
            'independent_unilateral_contact_fraction':float(unilateral.mean()),
            'bench_lift_verified':lifted,'bench_slip_verified':slipped})
    profile={'schema_version':1,'source':'independent_simulation_sensor_bench','status':'characterization_only',
       'provenance':provenance,'coverage':coverage,'measurements':summaries,
       'certified_contact_threshold_n':None,'fingertip_force_calibration':None,
       'limitations':['Manufacturer robot in a dedicated test rig; production drive/mesh changes require revalidation.',
         'Not a real-hardware force calibration or a universal grasp threshold.',
         'No camera extrinsics, object coordinates, task trajectories or prior-seed history are supplied.',
         'Condition verification uses bench instrumentation offline, never online task truth.',
         'Contact and a small opening do not prove lifted/stable grasp; verify current RGB-D motion.',
         'Unverified conditions are attempted experiments, not positive examples.']}
    validation={'complete':True,'coverage':coverage,'all_conditions_verified':all(coverage.values()),
       'all_no_implicit_open':all(r['regression']['no_implicit_open'] for r in results),
       'trials':len(results),'export_excludes_private_raw_geometry':True,'threshold_certified':False}
    return profile,validation

def validate_profile(p,robot_sha):
    if set(p)!={'schema_version','source','status','provenance','coverage','measurements','certified_contact_threshold_n','fingertip_force_calibration','limitations'}:raise ValueError('Unexpected profile fields')
    if p['schema_version']!=1 or p['source']!='independent_simulation_sensor_bench' or p['status']!='characterization_only':raise ValueError('Unapproved source/status')
    if p['provenance']['robot_urdf_sha256']!=robot_sha:raise ValueError('Robot profile mismatch')
    if p['certified_contact_threshold_n'] is not None or p['fingertip_force_calibration'] is not None:raise ValueError('Unvalidated calibration claim')
    expected={'robot_urdf_sha256','queue_sha256','bench_sha256','robot_asset_sha256','physics_dt_s'}
    if set(p['provenance'])!=expected or set(p['coverage'])!=set(SCENARIOS):raise ValueError('Invalid provenance/coverage')
    for k,v in p['provenance'].items():
        if k.endswith('sha256') and (not isinstance(v,str) or not re.fullmatch('[a-f0-9]{64}',v)):raise ValueError('Invalid hash')
    if p['provenance']['physics_dt_s']!=1/120:raise ValueError('Unexpected sample rate')
    if not all(type(v) is bool for v in p['coverage'].values()):raise ValueError('Invalid coverage flags')
    if not isinstance(p['measurements'],list) or not 1<=len(p['measurements'])<=60:raise ValueError('Invalid sample count')
    keys={'condition','repeat','drive_limit_n','condition_verified_on_independent_bench','split','measured_joint_force_abs_p10_p50_p90_n','finger_joint_position_mean_m','finger_speed_abs_p90_m_s','existing_candidate_rule_positive_fraction','independent_bilateral_contact_fraction','independent_unilateral_contact_fraction','bench_lift_verified','bench_slip_verified'}
    for r in p['measurements']:
        if set(r)!=keys or r['condition'] not in SCENARIOS:raise ValueError('Unexpected measurement field')
        if r['split'] not in ('holdout','characterization') or type(r['repeat']) is not int or not 0<=r['repeat']<10:raise ValueError('Invalid repeat')
        for key in ('condition_verified_on_independent_bench','bench_lift_verified','bench_slip_verified'):
            if type(r[key]) is not bool:raise ValueError('Invalid verification flag')
        for key,shape in [('measured_joint_force_abs_p10_p50_p90_n',(3,2)),('finger_joint_position_mean_m',(2,)),('finger_speed_abs_p90_m_s',(2,))]:
            a=np.asarray(r[key],dtype=float)
            if a.shape!=shape or not np.isfinite(a).all():raise ValueError('Invalid sensor summary')
        for key in ('existing_candidate_rule_positive_fraction','independent_bilateral_contact_fraction','independent_unilateral_contact_fraction'):
            if type(r[key]) not in (int,float) or not 0<=r[key]<=1:raise ValueError('Invalid fraction')
        if type(r['drive_limit_n']) not in (int,float) or not .1<=r['drive_limit_n']<=20:raise ValueError('Invalid drive limit')
    fixed_limits=build_profile([],p['provenance'])[0]['limitations']
    if p['limitations']!=fixed_limits:raise ValueError('Unexpected profile text')
    # Export strings are fixed descriptions, not copied arbitrary raw logs.
    return p

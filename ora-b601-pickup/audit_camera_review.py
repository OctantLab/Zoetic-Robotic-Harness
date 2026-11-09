"""Host-only measurement and evidence for the selected camera regression."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from camera_adapter import mount_transform_usd

parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args();root=args.run.resolve()
initial=json.loads((root/'frames/00-initial/selected/metadata.json').read_text())['physics_step']
rows=[]
for path in sorted((root/'frames').glob('*/selected/metadata.json')):
    data=json.loads(path.read_text())
    # This diagnostic's first timestamp annotation used the old B601 120 Hz
    # value. Preserve it, and correct from the actual native 250 Hz counters.
    if 'physics_dt_s' not in data:
        backup=path.with_name('metadata-original-time-annotation.json')
        if not backup.exists(): backup.write_bytes(path.read_bytes())
        data['original_simulation_seconds_annotation']=data['simulation_seconds']
        data['simulation_seconds']=(data['physics_step']-initial)*.004
        data['physics_dt_s']=.004
        data['time_annotation_correction']='Native RoboDojo uses 0.004s per physics step; execution-capture timeline was already correct.'
        path.write_text(json.dumps(data,indent=2))
    per_arm=[]
    for arm in ('left','right'):
        p=data['proprioception']['end_effectors'][arm]['pose_xyz_xyzw']
        ee=np.eye(4);ee[:3,:3]=Rotation.from_quat(p[3:]).as_matrix();ee[:3,3]=p[:3]
        relative=np.linalg.inv(ee)@np.asarray(data['cameras'][arm+'_wrist']['cam2world_cv'])
        expected=mount_transform_usd()@np.diag([1,-1,-1,1])
        pe=float(np.linalg.norm(relative[:3,3]-expected[:3,3]));ae=float(Rotation.from_matrix(expected[:3,:3].T@relative[:3,:3]).magnitude())
        depth=np.load(path.parent/(arm+'_wrist-depth.npz'))['depth']
        assert depth.dtype==np.float32 and depth.shape==(480,640)
        assert pe<.002 and ae<.01
        per_arm.append({'arm':arm,'position_error_m':pe,'orientation_error_rad':ae,'depth_dtype':str(depth.dtype),'depth_shape':list(depth.shape),'valid_positive_depth_fraction':float(np.mean(np.isfinite(depth)&(depth>0))), 'passed':True})
    row={'stage':data['stage'],'simulation_seconds':data['simulation_seconds'],'mount_and_depth_checks':per_arm}
    if data['stage'] in ('03-contact-open','04-closed','05-small-lift','06-lifted'):
        depth=np.load(path.parent/'right_wrist-depth.npz')['depth']
        roi=depth[220:228,303:311]
        row['reviewed_visible_scissors_patch']={'method':'manual RGB review, small fixed neck-region patch; not full object segmentation', 'roi_xyxy':[303,220,311,228],'optical_axis_depth_median_m':float(np.median(roi)),'finite_positive_fraction':float(np.mean(np.isfinite(roi)&(roi>0)))}
        assert row['reviewed_visible_scissors_patch']['finite_positive_fraction']==1.
    rows.append(row)
report={'mode':'host_only_camera_regression','autonomous_llm_trial':False,'new_model_calls':0,'mount_position_m':mount_transform_usd()[:3,3].tolist(),'declared_standoff_m':float(np.linalg.norm(mount_transform_usd()[:3,3])),'right_grasp_stage_images_manually_reviewed':True,'left_grasp_visibility_tested':False,'sensor_bracket_collision_model_present':False,'checks':rows,'limitations':['Fixed simulated optical mount, not a real-device calibration.','Fingers obscure some of the blade near contact; no claim of visibility for every object or pose.','Replay diagnoses the prior run camera view; no new autonomous success claimed.','No camera housing/bracket collision or real depth noise model was added.','Diagnostic still timestamp annotation corrected from native 250Hz steps, with originals retained; motion-video timeline was correct throughout.']}
out=root/'camera-review';out.mkdir(exist_ok=True);(out/'camera-validation.json').write_text(json.dumps(report,indent=2))
files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
files['MANUAL.txt']=hashlib.sha256((Path(__file__).parent/'MANUAL.txt').read_bytes()).hexdigest()
(out/'source-hashes.json').write_text(json.dumps(files,indent=2))
print(json.dumps({'stages':len(rows),'camera_checks':sum(len(r['mount_and_depth_checks']) for r in rows),'depth_patches':[{k:r[k] for k in ('stage','reviewed_visible_scissors_patch')} for r in rows if 'reviewed_visible_scissors_patch' in r]},indent=2))

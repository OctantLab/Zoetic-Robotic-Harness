"""Task-local public data projection. Never publishes the host run root."""
from pathlib import Path, PurePosixPath
from copy import deepcopy
import hashlib
import io
import json
import os
import shutil
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAMERAS = ('head', 'left_wrist', 'right_wrist')
READ_ONLY = ('task', 'robot', 'calibration', 'observations', 'history')
WRITABLE = ('work', 'memory')
#: Set by the worker from the original task's own public instruction before publishing.
MISSION = None
#: Set by the worker from config['robot'] ('b601' default, or 'arx_x5').
ROBOT = 'b601'
X5_ROOT = ROOT/'ora-runtime/robodojo-runtime/assets/Assets/Robots/x5'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def initialize_public(run):
    public = run/'public'
    public.mkdir(mode=0o700)
    for name in READ_ONLY+WRITABLE:
        (public/name).mkdir(mode=0o700)
    (public/'robot/tools').mkdir()
    save(public/'task/mission.json', {'task': MISSION, 'environment': 'simulation'})
    import memory_modes
    try:_config=json.loads((run/'config.json').read_text())
    except Exception:_config={}
    _memory=memory_modes.manifest_fields(_config)
    save(public/'task/manifest.json', {'run_id':uuid.uuid4().hex, 'prior_history_imported':_memory['prior_history_imported'],
        'cameras':CAMERAS, 'native_resolution':[640,480], 'memory_scope':_memory['memory_scope'],
        **{k:v for k,v in _memory.items() if k not in ('prior_history_imported','memory_scope')}})
    save(public/'history/index.json', [])
    save(public/'calibration/index.json', {'source':'current simulated renderer and robot links',
        'physical_independent_calibration':False, 'per_observation_calibration':True})
    import robot_profile
    if robot_profile.load(ROBOT)['public_design']['kind'] == 'x5_assets':
        return publish_x5_design(public)
    # Source is the robot-only manufacturer bundle. Resolve each mesh, then
    # rewrite every URI to a self-contained path; no host paths enter the URDF.
    source = ROOT/'work/ora-b601-pickup/robot/robot.urdf'
    tree = ET.parse(source)
    mesh_root = (ROOT/'work/b601-rs-20261022/isaac-upstream/urdf/00-arm-rs_asm-v3/meshes').resolve()
    import sys
    if str(ROOT/'work') not in sys.path: sys.path.insert(0, str(ROOT/'work'))
    from isaac_storage import link_shared_asset
    dest = public/'robot/design'
    (dest/'meshes').mkdir(parents=True)
    for mesh in tree.findall('.//mesh'):
        src = Path(mesh.attrib['filename']).resolve()
        if not src.is_relative_to(mesh_root) or not src.is_file():
            raise ValueError('robot mesh outside manufacturer bundle')
        out = dest/'meshes'/src.name
        link_shared_asset(src,out)  # hard link to the hash-pinned read-only shared copy
        mesh.set('filename','meshes/'+src.name)
    tree.write(dest/'robot.urdf',encoding='utf-8',xml_declaration=True)
    save(public/'robot/geometry-index.json', {'source':'manufacturer B601-RS design; not measured contact geometry',
        'source_urdf_sha256':sha(source), 'files':[{'path':str(p.relative_to(public/'robot')),'sha256':sha(p)}
                                               for p in sorted(dest.rglob('*')) if p.is_file()],
        'controlled_link':'gripper_end', 'local_approach_axis':[1,0,0], 'local_closing_axis':[0,1,0],
        'fingertip_force_calibration':'unavailable'})
    return public


def publish_x5_design(public):
    """RoboDojo's own ARX X5 URDF and meshes (pinned asset revision), robot-only."""
    import sys
    if str(ROOT/'work') not in sys.path: sys.path.insert(0, str(ROOT/'work'))
    from isaac_storage import link_shared_asset
    source = X5_ROOT/'X5A.urdf'
    tree = ET.parse(source)
    dest = public/'robot/design'
    (dest/'meshes').mkdir(parents=True)
    for mesh in tree.findall('.//mesh'):
        src = (X5_ROOT/mesh.attrib['filename']).resolve()
        if not src.is_relative_to((X5_ROOT/'meshes').resolve()) or not src.is_file():
            raise ValueError('robot mesh outside RoboDojo X5 asset bundle')
        out = dest/'meshes'/src.name
        if not out.exists(): link_shared_asset(src, out)
        mesh.set('filename', 'meshes/'+src.name)
    tree.write(dest/'robot.urdf', encoding='utf-8', xml_declaration=True)
    save(public/'robot/geometry-index.json', {'source':'RoboDojo ARX X5 asset (X5A.urdf, revision a14409d7); not measured contact geometry',
        'source_urdf_sha256':sha(source), 'files':[{'path':str(p.relative_to(public/'robot')),'sha256':sha(p)}
                                               for p in sorted(dest.rglob('*')) if p.is_file()],
        'controlled_link':'link6', 'local_approach_axis':[1,0,0], 'local_closing_axis':[0,1,0],
        'finger_pad_span_link6_x_m':[0.1426,0.1576], 'nominal_max_aperture_m':0.0888,
        'fingertip_force_calibration':'unavailable', 'jaw_aperture_calibration':'unavailable'})
    return public


def write_depth(path, array):
    import numpy as np
    if array.dtype != np.float32 or array.shape != (480,640):
        raise ValueError('invalid native depth shape/dtype')
    data=io.BytesIO(); np.save(data,array,allow_pickle=False)
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        z.writestr('depth.npy',data.getvalue())
    decoded=read_depth_bytes(Path(path).read_bytes())
    if decoded.tobytes()!=array.tobytes():raise ValueError('depth bitwise roundtrip failed')


def read_depth_bytes(data):
    import numpy as np
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if z.namelist()!=['depth.npy']:raise ValueError('unexpected NPZ members')
        info=z.getinfo('depth.npy')
        if info.file_size>640*480*4+4096:raise ValueError('depth decompression limit')
        a=np.load(io.BytesIO(z.read('depth.npy')),allow_pickle=False)
    if a.dtype!=np.float32 or a.shape!=(480,640):raise ValueError('invalid depth array')
    return a


def public_feedback(receipt):
    """Only commands, actual robot state and execution outcomes cross here."""
    r=receipt.get('receipt',receipt)
    keys=('action_id','action','execution_status','consumed','state_changed','motion_strategy',
          'failure_stage','failure_code','target_arms','native_actions','physics_steps',
          'native_action_budget','before','after','gripper_directives','gripper_targets_effective',
          'controller_feedback','command_invariant','started_unix_s','finished_unix_s','line_motion')
    out={k:r[k] for k in keys if k in r}
    if isinstance(out.get('line_motion'),dict):out['line_motion']={k:v for k,v in out['line_motion'].items() if k!='plan_timing'}  # host timing stays private
    out['arms']={arm:{k:v for k,v in detail.items() if k in
        ('targeted','interaction','pose_error','gripper_error','gripper_outcome','inactive_arm_drift','motion_progress')}
        for arm,detail in r.get('arms',{}).items()}
    out['claim_boundary']='execution outcome; does not determine grasp or task success'
    return out


class Publisher:
    def __init__(self,run,session):
        self.run,self.session=run,session
        self.public=initialize_public(run)
        self.started=time.monotonic();self.sequence=0;self.current=None;self.raw=None
        self.raw_names={}

    def publish(self,feedback=None):
        import numpy as np
        from PIL import Image
        raw,images=self.session.observe(self.run/'private-observations')
        source=self.run/'private-observations'/raw['observation_id']
        oid='obs-'+uuid.uuid4().hex[:16]
        dest=self.public/'observations'/oid;dest.mkdir()
        record={'observation_id':oid,'sequence':self.sequence,'captured_unix_s':raw['captured_unix_s'],
            'project_seconds':time.monotonic()-self.started,'simulation_seconds':self.session._clock()*.004,
            'remaining_native_control_ticks':max(0,int(self.session.environment.step_lim)-int(self.session.environment.take_action_cnt[0])),
            'proprioception':deepcopy(raw['proprioception']),'controller_feedback':deepcopy(raw['controller_feedback']),
            'missing_sensors':{'tactile':'unavailable','calibrated_fingertip_force':'unavailable','measured_motor_current':'unavailable'},
            'action_result':feedback,'cameras':{}}
        manager=self.session.environment.robot_manager
        for arm,robot in self.session.robots.items():
            art=manager.robot_key[manager.robot_list.index(robot)]
            state=record['proprioception']['end_effectors'][arm]
            for kind,ids in (('arm',robot.arm_joint_indices),('gripper',robot.gripper_joint_indices)):
                state[kind+'_joint_velocity']=art.data.joint_vel[0,ids].detach().cpu().tolist()
                state[kind+'_applied_drive_effort']=art.data.applied_torque[0,ids].detach().cpu().tolist()
            state['additional_feedback_source']={'velocity':'live simulated joint velocities; rad/s arm, m/s fingers',
                'effort':'simulator applied actuator effort buffer; Nm arm, N fingers; not calibrated fingertip force'}
        for camera in CAMERAS:
            d=dest/camera;d.mkdir()
            meta=raw['cameras'][camera]['files']
            with Image.open(source/meta['rgb_lossless_png']['path']) as im:im.convert('RGB').save(d/'rgb.jpg',quality=75)
            with_depth=self.session.config.get('depth_camera') is not False
            if with_depth:
                depth=np.load(source/meta['depth_numpy_m_f32']['path'],allow_pickle=False)
                write_depth(d/'depth.npz',depth)
            cal=json.loads((source/meta['calibration']['path']).read_text())
            public_cal={k:cal[k] for k in ('intrinsic_cv','extrinsic_cv','cam2world_cv','depth_kind',
                         'depth_unit','depth_array_order','policy_quaternion_order') if k in cal}
            public_cal.update(source='current simulated renderer and measured robot links',
                              physical_independent_calibration=False,image_size=[640,480])
            save(d/'calibration.json',public_cal)
            record['cameras'][camera]={'native_size':[640,480],'rgb_encoding':'JPEG quality 75',
                'depth_encoding':'lossless NPZ DEFLATE level 1, depth key, float32 optical Z metres' if with_depth else 'missing: depth camera is off in this run',
                'files':{name:{'path':'/observations/'+oid+'/'+camera+'/'+filename,'sha256':sha(d/filename)}
                         for name,filename in (('rgb','rgb.jpg'),('depth','depth.npz'),('calibration','calibration.json')) if with_depth or name!='depth'}}
            if not with_depth:record['missing_sensors']['depth']='unavailable: depth camera is off in this run'
        save(dest/'packet.json',record)
        save(self.public/'observations/latest.json',{'observation_id':oid,'packet':'/observations/'+oid+'/packet.json'})
        self.raw_names[raw['observation_id']]=oid
        self.raw=(raw,source)
        self.current=record;self.sequence+=1
        return record

    def history(self,entry):
        path=self.public/'history/index.json';index=json.loads(path.read_text())
        name=f'round-{len(index):04d}.json';save(self.public/'history'/name,entry)
        index.append({'path':'/history/'+name,'sha256':sha(self.public/'history'/name)})
        save(path,index)


def read_artifact(public, name, max_bytes=65536):
    """openat/O_NOFOLLOW for every component also blocks writable-dir races."""
    if not isinstance(name,str) or not name.startswith('/') or '\\' in name:
        raise ValueError('absolute sandbox path required')
    raw=name.split('/')[1:]
    if not raw or any(p in ('','.','..') for p in raw) or raw[0] not in READ_ONLY+WRITABLE:
        raise ValueError('path outside public roots')
    fd=os.open(public,os.O_RDONLY|os.O_DIRECTORY)
    try:
        for i,component in enumerate(raw):
            nxt=os.open(component,os.O_RDONLY|os.O_NOFOLLOW|(os.O_DIRECTORY if i<len(raw)-1 else 0),dir_fd=fd)
            os.close(fd);fd=nxt
        import stat
        st=os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):raise ValueError('regular files only')
        if name.endswith('.npz'):
            if st.st_size>2_000_000:raise ValueError('depth compressed size limit')
            data=os.read(fd,2_000_001);a=read_depth_bytes(data)
            import numpy as np
            return {'path':name,'sha256':hashlib.sha256(data).hexdigest(),'shape':list(a.shape),'dtype':str(a.dtype),
                    'finite_fraction':float(np.isfinite(a).mean()),'full_array_available_to_cli':True}
        if st.st_size>max_bytes:raise ValueError('artifact exceeds requested read limit; use CLI on approved path')
        data=os.read(fd,max_bytes+1)
        return {'path':name,'sha256':hashlib.sha256(data).hexdigest(),'text':data.decode('utf-8')}
    finally:os.close(fd)

"""Trusted per-execution mount configuration; never accepted through model RPC."""
from pathlib import Path
import json, shutil, uuid, hashlib, xml.etree.ElementTree as ET
READ_ONLY = ('task','robot','calibration','observations','history')
WRITABLE = ('work','memory')
def mount_args(root):
    if root is None: return []
    root=Path(root)
    if root.is_symlink() or not root.is_dir(): raise ValueError('Invalid run root')
    args=[]
    for name in READ_ONLY+WRITABLE:
        child=root/name
        if child.is_symlink() or not child.is_dir(): raise ValueError('Invalid run mount')
        args += ['--bind' if name in WRITABLE else '--ro-bind', str(child.resolve()), '/'+name]
    return args

def initialize(root, task, robot, calibration=None, gripper_profile_dir=None):
    root=Path(root);root.mkdir(mode=0o700)
    for name in READ_ONLY+WRITABLE: (root/name).mkdir(mode=0o700)
    manifest={'run_id':uuid.uuid4().hex,'version':2,'memory_scope':'this execution only',
              'prior_runs_imported':False,'robot_geometry_source':'manufacturer URDF only'}
    (root/'task/manifest.json').write_text(json.dumps(manifest,indent=2))
    shutil.copyfile(task,root/'task/mission.json')
    shutil.copyfile(robot,root/'robot/kinematics.json')
    tools=root/'robot/tools';tools.mkdir()
    for name in ('robot_tools.py','geometry.py','audit.py'):
        shutil.copyfile(Path(__file__).with_name(name),tools/name)
    (root/'history/index.json').write_text('[]')
    (root/'calibration/index.json').write_text(json.dumps({'status':'available' if calibration else 'unavailable'}))
    if calibration: shutil.copyfile(calibration,root/'calibration/independent.json')
    source=Path(__file__).resolve().parents[1]/'b601-rs-20261022/isaac-upstream/urdf/00-arm-rs_asm-v3'
    urdf=source/'urdf/00-arm-rs_asm-v3.urdf'
    index={'status':'unavailable','files':[], 'note':'Design geometry, not scene geometry or measured calibration.'}
    if urdf.is_file():
        dest=root/'robot/design'; dest.mkdir()
        document=ET.parse(urdf)
        for mesh in document.findall('.//mesh'):
            filename=mesh.attrib['filename']
            relative=filename.split('/meshes/',1)[-1]
            src=source/'meshes'/relative
            if not src.is_file() or source.resolve() not in src.resolve().parents:
                raise ValueError('Robot mesh outside manufacturer bundle or missing: '+filename)
            out=dest/'meshes'/relative;out.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,out)
            mesh.set('filename','meshes/'+relative)
        document.write(dest/'robot.urdf',encoding='utf-8',xml_declaration=True)
        index['status']='available'
        for item in sorted(dest.rglob('*')):
            if item.is_file(): index['files'].append({'path':str(item.relative_to(root/'robot')),'sha256':hashlib.sha256(item.read_bytes()).hexdigest()})
        index['source_urdf_sha256']=hashlib.sha256(urdf.read_bytes()).hexdigest()
    (root/'robot/geometry-index.json').write_text(json.dumps(index,indent=2))
    # Independent frozen robot characterization is not seed history or camera calibration.
    profile_dir=Path(gripper_profile_dir) if gripper_profile_dir is not None else Path(__file__).parent/'calibration_profiles'
    if gripper_profile_dir is None and (profile_dir/'current.json').is_file():
        version=json.loads((profile_dir/'current.json').read_text())['version']
        import re
        if not re.fullmatch(r'[A-Za-z0-9_-]+',version):raise ValueError('Invalid frozen profile version')
        profile_dir=profile_dir/version
    approval=profile_dir/'approved.json'
    if approval.is_file():
        from gripper_profile import validate_profile
        approved=json.loads(approval.read_text());path=profile_dir/'gripper_sensor_profile.json'
        for name,sha in approved.get('controller_dependencies',{}).items():
            if name not in ('robot_feedback.py','geometry.py') or hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()!=sha:
                raise ValueError('Gripper feedback/kinematics changed since characterization')
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=approved.get('sha256'):
            raise ValueError('Frozen independent sensor profile missing or changed')
        profile=validate_profile(json.loads(path.read_text()),json.loads(Path(robot).read_text())['source_sha256'])
        if profile['provenance']['queue_sha256']!=hashlib.sha256((Path(__file__).parent/'robot_queue.py').read_bytes()).hexdigest():
            raise ValueError('Gripper controller changed since characterization')
        shutil.copyfile(path,root/'calibration/gripper_sensor_profile.json')
        ci=json.loads((root/'calibration/index.json').read_text())
        ci['gripper_sensor_profile']={'path':'/calibration/gripper_sensor_profile.json','sha256':approved['sha256'],
            'status':profile['status'],'camera_extrinsics_provided':False}
        (root/'calibration/index.json').write_text(json.dumps(ci,indent=2))
    from device_information import install
    install(root,robot)
    return root

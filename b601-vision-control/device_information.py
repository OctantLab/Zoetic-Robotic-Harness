"""Public device-only commissioning inventory. No simulator or scene imports.

The frozen JSON/TXT are authored from manufacturer robot assets and approved
independent characterization. Missing measurements remain explicitly missing.
"""
import hashlib
import json
from pathlib import Path
import shutil

SOURCE=Path(__file__).resolve().parent

def install(root,robot):
    root=Path(root)
    path=SOURCE/'device_information.json'
    document=json.loads(path.read_text())
    if document['robot_urdf_sha256']!=json.loads(Path(robot).read_text())['source_sha256']:
        raise ValueError('Device information belongs to a different robot')
    if document['schema_version']!=1 or document['environment_geometry_included']:
        raise ValueError('Invalid device information bundle')
    for name,digest in document['source_dependencies'].items():
        p=SOURCE/name
        if not p.resolve().is_relative_to(SOURCE) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Device information dependency changed: '+name)
    for name in ('device_information.json','device_information.txt'):
        shutil.copyfile(SOURCE/name,root/'calibration'/name)
    info={'path':'/calibration/device_information.json','guide':'/calibration/device_information.txt',
          'version':document['version'],'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'contains_unmeasured_checklist_items':True,'not_a_camera_extrinsic_calibration':True}
    index=json.loads((root/'calibration/index.json').read_text())
    index['device_information']=info
    (root/'calibration/index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2))
    manifest=json.loads((root/'task/manifest.json').read_text())
    manifest['device_information']=info
    (root/'task/manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    return info

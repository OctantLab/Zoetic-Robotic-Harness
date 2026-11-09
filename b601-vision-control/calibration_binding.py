"""Host-only validity binding; never exports camera construction or host paths.

Capture a mount record while collecting an independent calibration dataset.
Changing camera installation code/config invalidates it conservatively. This
binding verifies applicability, not measurement accuracy or dataset provenance.
"""
import argparse
import hashlib
import json
from pathlib import Path
from geometry import Calibration

HERE=Path(__file__).resolve().parent
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mount_fingerprint(source=HERE):
    source=Path(source)
    files={'fixed_configuration':source/'fixed_camera.json',
           'camera_adapter':source/'isaac_adapter.py',
           'manufacturer_robot':source/'robot.json',
           'mounted_robot_asset':source.parent/'b601-rs-20261022/isaac-upstream/usd/RS-rebot-dev-arm/RS-rebot-dev-arm.usda'}
    # Hashes only: this file remains with the host; no scene/config bytes to CLI.
    return {name:sha(path) for name,path in files.items()}

def bind_calibration(calibration,mount_record,source=HERE):
    path=Path(calibration);record=json.loads(Path(mount_record).read_text())
    if record!={'schema_version':1,'mount_fingerprint':mount_fingerprint(source)}:
        raise ValueError('Camera mount changed or invalid collection-time mount record')
    Calibration(json.loads(path.read_text()),json.loads((Path(source)/'robot.json').read_text()))
    out=path.with_suffix('.mount-binding.json')
    value=dict(record,calibration_sha256=sha(path))
    with out.open('x') as handle:json.dump(value,handle,indent=2)
    return value

def validate_bound_calibration(calibration,source=HERE):
    path=Path(calibration)
    value=json.loads(path.with_suffix('.mount-binding.json').read_text())
    expected={'schema_version':1,'mount_fingerprint':mount_fingerprint(source),'calibration_sha256':sha(path)}
    if value!=expected:raise ValueError('Calibration or camera mount changed; independently recalibrate')
    return Calibration(json.loads(path.read_text()),json.loads((Path(source)/'robot.json').read_text()))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',type=Path,required=True,help='New host-only collection-time record')
    a=p.parse_args()
    with a.record.open('x') as handle:json.dump({'schema_version':1,'mount_fingerprint':mount_fingerprint()},handle,indent=2)

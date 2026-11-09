"""Build policy-safe B601 geometry exclusively from manufacturer robot files."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'ORA'))
from inspect_archived_finger_geometry import transform, vertices

DEST = ROOT / 'ORA/ora/extensions/b601/descriptor.json'

def build():
    from ora.agent.composition.embodiment import validate_embodiment_descriptor, _projected_fact_inventory
    template = ROOT / 'ORA/ora/policy/embodiments/arx-x5/descriptor-public-geometry-v5.json'
    d = json.loads(template.read_text())
    d.update(descriptor_id='b601_rs_manufacturer_v1', embodiment_id='b601_rs', display_name='B601-RS dual arms')
    d['identity'] = dict(manufacturer='Seeed/reBot', model='B601-RS', variant='two fixed-base B601-RS instances', base_mobility='fixed')
    robot_path = HERE / 'robot/robot.urdf'
    robot = ET.parse(robot_path).getroot()
    fingers, sources = [], [robot_path]
    for side in ('left', 'right'):
        joint = robot.find(f"joint[@name='joint_{side}']")
        t = transform(joint.find('origin'))
        points = []
        for collision in robot.findall(f"link[@name='gripper_{side}']/collision"):
            mesh = collision.find('geometry/mesh'); path = Path(mesh.get('filename'))
            v = vertices(path) * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            tc = t @ transform(collision.find('origin'))
            points.append(v @ tc[:3,:3].T + tc[:3,3]); sources.append(path)
        points = np.concatenate(points)
        axis = t[:3,:3] @ np.fromstring(joint.find('axis').get('xyz'), sep=' ')
        fingers.append(dict(id=f'finger_{len(fingers)+1}', opening_direction_local=axis.tolist(),
                            collision_bounds_m=dict(minimum=points.min(0).tolist(), maximum=points.max(0).tolist())))
    for arm, point, gripper in zip(('left', 'right'), d['control']['controlled_points'], d['geometry']['grippers']):
        point.update(id=f'{arm}_gripper_end', source_name='gripper_end')
        gripper.pop('reference_parameters', None)
        gripper['contact_geometry'].update(controlled_point=point['id'], fingers=deepcopy(fingers))
    # Full-finger reference v1 does not claim measured aperture or pad calibration.
    d['geometry']['card_projection'] = 'full_finger_reference_v1'
    facts = list(_projected_fact_inventory(d))
    d['provenance'] = dict(runtime_truth='compiled_model', sources=[dict(
        source_id='b601_manufacturer_geometry_extractor', kind='policy_runtime_adapter',
        uri='local://work/ora-b601-pickup/build_public_geometry.py',
        revision='manufacturer-mesh-extractor-v1',
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), supports=facts)])
    d = validate_embodiment_descriptor(d)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(d, indent=2)+'\n')
    provenance = dict(schema='b601.public-robot-geometry.v1', descriptor_sha256=hashlib.sha256(DEST.read_bytes()).hexdigest(),
        source_files=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],
        contact_center_local_m=[-.0075,0,0], empty_close_nominal_encoder=0.,
        physical_aperture_calibrated=False, measured_contact_force_calibrated=False,
        claim='manufacturer collision mesh bounds; not measured contact, scene geometry, or grasp guarantee')
    (HERE/'robot/public-geometry-provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    return provenance

if __name__ == '__main__': print(json.dumps(build(), indent=2))

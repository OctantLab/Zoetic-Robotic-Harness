"""Install B601's own jaw geometry into ORA's existing clearance/symmetry tools.

No X5 joint-six isolation claim or empirically calibrated aperture is borrowed.
The geometry is design information. Holding estimates remain encoder heuristics.
"""
from pathlib import Path
import hashlib
import json
from ora.agent.tools import observed_clearance_geometry as cg, observed_clearance as oc
from ora.agent.tools.observed_clearance_runtime import JawGeometry
from ora.agent.tools import grasp_jaw_symmetry, move_pose_reach

HERE = Path(__file__).resolve().parent
DESCRIPTOR = HERE.parents[1] / 'ORA/ora/extensions/b601/descriptor.json'
CONVENTION = 'b601_gripper_end'

def binding():
    p = json.loads((HERE/'robot/public-geometry-provenance.json').read_text())
    actual = hashlib.sha256(DESCRIPTOR.read_bytes()).hexdigest()
    if actual != p['descriptor_sha256']: raise ValueError('B601 public geometry descriptor drift')
    # Verify the installed robot design too; no environment asset is accessed.
    if hashlib.sha256((HERE/'robot/robot.urdf').read_bytes()).hexdigest() != p['source_files'][0]['sha256']:
        raise ValueError('B601 robot design changed: rebuild its public geometry')
    return dict(path='ora/extensions/b601/descriptor.json', sha256=actual)

def install():
    if getattr(cg.load_jaw_geometry_v2, '_b601', False): return
    original = cg.load_jaw_geometry_v2
    def load(path, convention):
        if convention != CONVENTION: return original(path, convention)
        from ora.agent.composition.embodiment import load_embodiment_descriptor
        if Path(path).resolve() != DESCRIPTOR.resolve(): raise ValueError('Unbound B601 geometry')
        binding()
        d = load_embodiment_descriptor(path)
        return {arm: JawGeometry(
            fingers=tuple(oc.FingerBounds(minimum=f['collision_bounds_m']['minimum'],
                maximum=f['collision_bounds_m']['maximum'], opening_direction=f['opening_direction_local'])
                for f in gripper['contact_geometry']['fingers']),
            reference_finger_qpos=(0.,0.), empty_close_reference=0.,
            contact_center_local=(-.0075,0.,0.), wrist_cameras=(f'{arm}_wrist',),
            root_face=oc.root_face([1.,0.,0.]))
            for arm,gripper in zip(('left','right'),d['geometry']['grippers'])}
    load._b601 = True
    cg.load_jaw_geometry_v2 = load
    # A declared symmetric jaw with no proof that joint six is the limiting
    # joint. Generic grasp selection uses the true minimum joint-limit margin;
    # empty-jaw move selection preserves exact reachable poses and only flips
    # an unreachable requested orientation. All joint6-only values stay null.
    # Keep the upstream measured X5 isolation table immutable. Grasp symmetry
    # already handles an absent isolation bound generically. Only the move
    # eligibility registry needs this additional supported convention.
    move_pose_reach.ISOLATION_BOUNDS = {**grasp_jaw_symmetry.ISOLATION_BOUNDS, CONVENTION: None}

import hashlib
import json

import numpy as np
import pytest
from shapely.geometry import Point

from egg_pose_audit import seat_at_plane, visible_result


def box():
    import trimesh
    mesh = trimesh.creation.box(extents=[2, 2, 2])
    return mesh.vertices, mesh.faces


def test_socket_section_containment_boundary_and_submerged():
    verts, faces = box()
    holes = [Point(0, 0).buffer(2)]
    assert seat_at_plane(verts, faces, 0, holes)['socket_id'] == 'socket_0'
    assert seat_at_plane(verts + [1.5, 0, 0], faces, 0, holes)['inside'] is None
    assert seat_at_plane(verts + [0, 0, 4], faces, 0, holes)['inside'] is False
    assert seat_at_plane(verts - [0, 0, 4], faces, 0, holes)['inside'] is None


def test_same_step_distance_closed_mesh_witness_and_wrong_phase(tmp_path):
    vertices, faces = box()
    triangles = vertices[faces]
    key = hashlib.sha256(triangles.tobytes()).hexdigest()
    file = f'visible-{key}.npy'
    np.save(tmp_path / file, triangles)
    spec = {'file': file, 'sha256': key}
    (tmp_path / 'metadata.json').write_text(json.dumps({'geometry': {'f': spec, 'e': spec}}))
    row = {'step': 10, 'source_step': 10, 'sampling_phase': 'post_native_sim_step',
           'positions': {'f': [0, 0, 0], 'e': [.005, 0, 0]},
           'orientations_xyzw': dict.fromkeys(('f', 'e'), [0, 0, 0, 1])}
    value = visible_result(tmp_path, row, 'f', 'e')
    assert value['gap_mm'] == pytest.approx(3)
    assert value['penetration_lower_bound_mm'] == 0
    row['positions']['e'] = [.001, .0002, .0001]
    value = visible_result(tmp_path, row, 'f', 'e')
    assert value['gap_mm'] == 0
    assert value['penetration_lower_bound_mm'] > 0
    row['source_step'] = 9
    value = visible_result(tmp_path, row, 'f', 'e')
    assert value['gap_mm'] is None and 'clock' in value['missing_reason']


def test_post_step_reads_active_only_and_withholds_non_single_step():
    from types import SimpleNamespace
    from egg_pose_audit import EggPoseAudit
    audit = EggPoseAudit.__new__(EggPoseAudit)
    clock = [10]
    action = [None]
    audit.closed = False
    audit.last = 9
    audit.session = SimpleNamespace(backend=SimpleNamespace(physics_step=lambda: clock[0]))
    audit.active = lambda: action[0]
    audit.static_basket = None
    audit.rigids = {'target0': SimpleNamespace(get_transforms=lambda: [[1., 2., 3., 0., 0., 0., 1.]])}
    audit.articulations, audit.rows = [], []
    audit.hinge_limits = None
    audit.gpu_pair_tensor = None
    audit._post_step()
    assert audit.rows == []
    action[0], clock[0] = 'action', 11
    audit._post_step()
    first = audit.rows[0]
    assert first['source_step'] == 11 and first['positions']['target0'] == [1., 2., 3.]
    clock[0] = 13
    audit._post_step()
    assert audit.rows[-1]['source_step'] is None and not audit.rows[-1]['positions']

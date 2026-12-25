from types import SimpleNamespace
import numpy as np
from egg_pair_tensor import EGGS, FILTERS, EggPairTensor, observe


def test_tensor_mapping_clocks_and_channel_errors():
    actors = {k:'/World/' + k for k in (*EGGS, *FILTERS)}
    matrix = np.zeros((1,6,3))
    matrix[0,1,0] = 3
    view = SimpleNamespace(sensor_count=1, filter_count=6, get_contact_force_matrix=lambda dt:matrix,
                           get_friction_data=lambda dt: ([],[],[],[]))
    tensor = EggPairTensor(SimpleNamespace(create_rigid_contact_view=lambda *a, **kw:view), actors, .004)
    rows = {}
    for step in (1,2,3):
        matrix[0,1,0] = step
        sample = tensor.sample(step)
        assert 'friction_error' in sample['eggs']['target0']
        rows[step] = {'gpu_pair_tensor': sample, 'source_step':step if step < 3 else None, 'action_id':'a'}
    findings = {}
    out = observe(tensor.scope, rows, lambda *a:{'gap_mm':4}, lambda *a:str(a), findings)
    positive = out['first_and_peak_nonzero_by_action']
    assert len(positive) == 4 and positive[0]['actor'] == FILTERS[1]
    assert positive[0]['first']['source_step'] == 1 and positive[0]['peak']['normal_force_N'] == 2
    assert all(f['distance_m'] == .004 and f['kind'].startswith('gpu_tensor_') for f in findings.values())
    view.filter_count = 5
    invalid = EggPairTensor(SimpleNamespace(create_rigid_contact_view=lambda *a, **kw:view), actors, .004)
    assert not invalid.views and set(invalid.scope['unavailable']) == set(EGGS)

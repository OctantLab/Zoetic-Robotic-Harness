import gzip
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import stack_evaluation as stack


def cube():
    vertices = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                         [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]) * 10.
    faces = [[0,1,2],[0,2,3],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
             [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]]
    return vertices[faces]


@pytest.mark.parametrize("height,offset,expected", [(20.,0.,True),(70.,0.,False),(20.,200.,False),(0.,0.,False)])
def test_unordered_block_stack(height, offset, expected):
    names = stack.TASK_LABELS["stack_blocks"]
    mesh = stack.Surface(cube())
    poses = {n:(Rotation.identity(),np.array([offset if n==names[0] else 0.,0.,(2-i)*height]))
             for i,n in enumerate(names)}
    result = stack.inspect("stack_blocks",dict.fromkeys(names,mesh),poses)
    assert result["geometry_compatible"] is expected
    if expected:
        assert result["bottom_to_top"]==list(reversed(names))


def test_final_host_keeps_geometry_when_force_record_is_missing(monkeypatch):
    names=stack.TASK_LABELS["stack_blocks"]
    records=SimpleNamespace(layout_records_by_env=[[dict(label=n,prim_path="/"+n) for n in names]])
    manager=SimpleNamespace(object_records_by_type={"Rigid":records},get_instance_pose=lambda _,label:([0,0,names.index(label)*.02],[1,0,0,0]))
    usd=SimpleNamespace(get_context=lambda:SimpleNamespace(get_stage=lambda:object()))
    monkeypatch.setitem(sys.modules,"omni",SimpleNamespace(usd=usd))
    monkeypatch.setitem(sys.modules,"omni.usd",usd)
    monkeypatch.setattr(stack,"visible_mesh",lambda stage,path:cube())
    session=SimpleNamespace(config={"task":"stack_blocks"},environment=SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=manager)))
    result=stack.evaluate(session)
    assert result["geometry_compatible"]
    assert result["support"]["available"] is False
    assert result["support"]["supported_each_step_with_open_grippers"] is None


def test_directional_impulses_and_measured_release(tmp_path):
    paths={name:"/rigid/block/"+name for name in stack.TASK_LABELS["stack_blocks"]}
    a,b,c=list(paths)
    root=tmp_path/"private-drive-diagnostics";root.mkdir()
    (root/"completion.json").write_text('{"complete":true,"errors":[]}')
    with gzip.open(root/"physics.jsonl.gz","wt") as force,gzip.open(tmp_path/"private-physics.jsonl.gz","wt") as poses:
        for tick in range(1,501):
            poses.write(json.dumps(dict(step=tick,robot={"end_effectors":{"left":{"gripper":1.},"right":{"gripper":1.}}},
                                        blocks=[{"label":n,"position_m":[0,0,0]} for n in paths]))+"\n")
            force.write(json.dumps(dict(kind="physics",physics_step=tick))+"\n")
            pairs=[(paths[a],"/World/Table/top",1.),(paths[a],paths[b],-1.),(paths[c],paths[b],1.)]
            if tick==5:pairs.append((paths[c],"/World/robot0/finger",.1))
            for x,y,z in pairs:
                force.write(json.dumps(dict(kind="contact",actor0=x,actor1=y,callback_delivery_physics_clock=tick,
                                            contacts=[{"impulse":[0,0,z]}]))+"\n")
    result=stack.archive_support(tmp_path,paths,[a,b,c],500)
    assert all(o["upward_support_steps"]==500 for o in result["objects"].values())
    assert result["objects"][c]["last_robot_impulse_delivery_step"]==5
    assert result["objects"][c]["unexpected_contact_steps"]==1
    assert not result["supported_each_step_with_open_grippers"]
    assert result["both_grippers_open_since_step"]==1
    with pytest.raises(ValueError,match="consecutive object"):
        stack.archive_support(tmp_path,paths,[a,b,c],501)


def test_disabled_contact_archive_is_explicit(tmp_path):
    diag = tmp_path / 'private-drive-diagnostics'
    diag.mkdir()
    (diag / 'contact-coverage.json').write_text('{"state":"not_collected"}')
    with pytest.raises(ValueError, match='not collected'):
        stack.archive_support(tmp_path, {}, [], 500)


def test_contact_pairs_and_missing_source_step(tmp_path):
    from collections import Counter
    from io import StringIO
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ora-b601-pickup'))
    from drive_diagnostics import DriveDiagnostics, has_physical_interaction, retain_pair
    assert retain_pair('stack_blocks', ('/env/rigid/block/a', '/env/Table/top'))
    assert retain_pair('stack_blocks_random', ('/env/rigid/block/a', '/env/Table/top'))
    assert retain_pair('stack_blocks_by_language', ('/env/rigid/cube/a', '/env/Table/top'))
    assert retain_pair('stack_bowls_random', ('/env/rigid/bowl/a', '/env/Table/top'))
    assert retain_pair('classify_objects', ('/env/rigid/item_0', '/env/geometry/basket/b0'))
    assert retain_pair('insert_tubes', ('/env/rigid/tube/t0', '/env/Table/top'))
    tube = '/World/envs/env_0/rigid/test_tube/test_tube_2_1'
    slot = '/World/envs/env_0/geometry/test_tube_slot/test_tube_slot_0_4'
    for support in (slot, '/World/envs/env_0/Table/Table_0'):
        assert retain_pair('insert_tubes', (tube, support))
        assert retain_pair('insert_tubes', (support, tube))
    assert retain_pair('hang_mugs', ('/env/rigid/mug/m0', '/env/Table/top'))
    assert retain_pair('hang_mugs_random', ('/env/rigid/mug/m0', '/env/Table/top'))
    assert retain_pair('push_T', ('/env/rigid/tee/t0', '/env/Table/top'))
    assert retain_pair('stack_blocks', ('/env/rigid/block/a', '/env/rigid/block/b'))
    assert retain_pair('deposit_coin', ('/env/rigid/coin/a', '/env/geometry/piggy_bank/b'))
    assert retain_pair('play_Xylophone', ('/env/rigid/mallet/a', '/env/geometry/xylophone/b'))
    assert not retain_pair('stack_blocks', ('/env/background/a', '/env/background/b'))
    assert not retain_pair('stack_blocks_random', ('/env/rigid/distractor/a', '/env/Table/top'))
    assert retain_pair('stack_blocks', ('/env/robot0/link1', '/env/background/b'))
    # Tasks outside SUBJECT_PATHS drop static/distractor-only pairs while keeping robot & subject interactions.
    assert not retain_pair('fasten_screws', ('/env/background/prop', '/env/Table/top'))
    assert not retain_pair('fasten_screws', ('/env/rigid/cup_prop', '/env/Table/top'), distractor_paths=('/env/rigid/cup_prop',))
    assert retain_pair('fasten_screws', ('/env/rigid/screw/s0', '/env/rigid/cup_prop'), distractor_paths=('/env/rigid/cup_prop',))
    assert retain_pair('fasten_screws', ('/env/rigid/screw/s0', '/env/articulation/board/link0'))
    assert not has_physical_interaction([{'impulse': [0., 0., 0.], 'separation_m': 0.005}])
    assert has_physical_interaction([{'impulse': [0., 0., 0.], 'separation_m': 0.0012}])
    assert has_physical_interaction([{'impulse': [0., 0., 1e-4], 'separation_m': 0.010}])
    diag = DriveDiagnostics.__new__(DriveDiagnostics)
    diag.totals = {'current_step_buffer': Counter()}
    diag.interface = None
    diag.source_stream = StringIO()
    assert diag.sample_buffer(10, 13) is False
    assert diag.sample_buffer(13, 14) is False
    assert all(not item['available'] for item in map(json.loads, diag.source_stream.getvalue().splitlines()))
    assert diag.totals['current_step_buffer']['unavailable_steps'] == 2


def test_single_copy_source_contacts_speculative_filter_and_private_marker(tmp_path, monkeypatch):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ora-b601-pickup'))
    import drive_diagnostics as dd
    import private_marker as pm

    monkeypatch.setattr(dd, 'readback', lambda session: {'left': {'joint_names': []}})
    paths = {name: f'/World/envs/env_0/rigid/block/{name}' for name in stack.TASK_LABELS['stack_blocks']}
    a, b, c = list(paths)
    distractor = '/World/envs/env_0/rigid/prop/mug_distractor'

    clock = {'step': 0}
    cur_report = {'headers': [], 'data': []}

    class FakeInterface:
        def __init__(self):
            self.cb = None
        def subscribe_contact_report_events(self, fn):
            self.cb = fn
            return 'sub-token'
        def get_contact_report(self):
            return cur_report['headers'], cur_report['data']

    iface = FakeInterface()
    fake_physx = SimpleNamespace(get_physx_simulation_interface=lambda: iface)
    monkeypatch.setitem(sys.modules, 'omni', SimpleNamespace(physx=fake_physx))
    monkeypatch.setitem(sys.modules, 'omni.physx', fake_physx)

    def make_header(a0, a1, offset, count):
        return SimpleNamespace(actor0=a0, actor1=a1, collider0=a0 + '/col', collider1=a1 + '/col',
                               contact_data_offset=offset, num_contact_data=count)

    def make_pt(imp, sep):
        return SimpleNamespace(impulse=imp, separation=sep, normal=[0., 0., 1.], position=[0., 0., 0.8])

    layout_records = [
        *[{'label': k, 'prim_path': v} for k, v in paths.items()],
        {'label': None, 'prim_path': distractor},
    ]
    lm = SimpleNamespace(object_records_by_type={'Rigid': SimpleNamespace(layout_records_by_env=[layout_records])})
    def raw_sim_step(*args, **kwargs):
        clock['step'] += 1
        if iface.cb:
            iface.cb(cur_report['headers'], cur_report['data'])

    env = SimpleNamespace(
        robot_manager=SimpleNamespace(robot_list=[], robot_key=[]),
        scene_manager=SimpleNamespace(layout_manager=lm),
        sim_step=raw_sim_step,
    )
    session = SimpleNamespace(
        output_root=tmp_path,
        config={'task': 'stack_blocks', 'contact_diagnostics': True},
        robots={},
        environment=env,
        _clock=lambda: clock['step'],
    )
    (tmp_path / 'public').mkdir()
    pm.enable(tmp_path)
    try:
        diag = dd.DriveDiagnostics(session)
        assert diag.distractor_paths == (distractor,)
        diag.context = {'action_id': 'act-stack', 'segment': 0}
        diag.last_context = diag.context
        with gzip.open(tmp_path / 'private-physics.jsonl.gz', 'wt') as poses:
            for tick in range(1, 501):
                pts = [
                    make_pt([0., 0., 1.0], 0.0),       # 0: a on Table
                    make_pt([0., 0., -1.0], 0.0002),   # 1: a supporting b
                    make_pt([0., 0., 1.0], 0.0001),    # 2: c supported by b
                    make_pt([0., 0., 0.0], 0.025),     # 3: speculative distant zero-impulse a <-> c
                    make_pt([0., 0., 2.0], 0.0),       # 4: distractor on Table (filtered)
                ]
                hdrs = [
                    make_header(paths[a], '/World/Table/top', 0, 1),
                    make_header(paths[a], paths[b], 1, 1),
                    make_header(paths[c], paths[b], 2, 1),
                    make_header(paths[a], paths[c], 3, 1),
                    make_header(distractor, '/World/Table/top', 4, 1),
                ]
                if tick == 5:
                    pts.append(make_pt([0., 0., 0.2], 0.0))
                    hdrs.append(make_header(paths[c], '/World/robot0/finger', 5, 1))
                for h in hdrs:
                    h.contact_event_physics_step = tick
                cur_report['headers'] = hdrs
                cur_report['data'] = pts
                env.sim_step()
                poses.write(json.dumps({
                    'step': tick,
                    'robot': {'end_effectors': {'left': {'gripper': 1.0}, 'right': {'gripper': 1.0}}},
                    'blocks': [{'label': n, 'position_m': [0.0, 0.0, 0.0]} for n in paths],
                }) + '\n')
        diag.receipt({'action_id': 'act-stack', 'action': 'wait_ticks', 'execution_status': 'completed', 'arms': {}})
        # Fallback check: if interface becomes unavailable on an action step, non-robot contacts fall back to physics.jsonl.gz.
        diag.interface = None
        cur_report['headers'] = [make_header(paths[a], '/World/Table/top', 0, 1)]
        cur_report['data'] = [make_pt([0., 0., 1.0], 0.0)]
        env.sim_step()
        diag.context = None
        diag.close()

        # Verify physics.jsonl.gz kept ONLY robot contacts during steps 1..500 + the 1 fallback non-robot contact at step 501.
        phys_contacts = [
            json.loads(l) for l in gzip.open(diag.root / 'physics.jsonl.gz', 'rt')
            if json.loads(l).get('kind') == 'contact'
        ]
        assert len(phys_contacts) == 2
        assert any('robot' in r['actor1'] for r in phys_contacts)
        assert any(r['callback_delivery_physics_clock'] == 501 and r['actor0'] == paths[a] for r in phys_contacts)

        # Verify source-contacts.jsonl.gz wrote each interacting subject pair ONCE per step and dropped speculative + distractor noise.
        src_contacts = [
            json.loads(l) for l in gzip.open(diag.root / 'source-contacts.jsonl.gz', 'rt')
            if json.loads(l).get('kind') == 'contact'
        ]
        assert len(src_contacts) == 500 * 3 + 1  # 3 block support pairs * 500 steps + 1 robot contact at step 5

        act_diag = json.loads((diag.root / 'actions.jsonl').read_text().splitlines()[0])
        cf = act_diag['contact_filter']
        assert cf['filtered'] == 1000  # 500 callback + 500 buffer distractor-table headers
        assert cf['dropped_speculative_zero_impulse'] == 1000  # 500 callback + 500 buffer distant zero-impulse headers
        assert cf['deduped_to_source_buffer'] == 1500  # 3 non-robot pairs * 500 steps deduplicated from physics.jsonl.gz

        support = stack.archive_support(tmp_path, paths, [a, b, c], 500)
        assert support['available'] is True
        assert all(o['upward_support_steps'] == 500 for o in support['objects'].values())
        assert support['objects'][c]['last_robot_impulse_source_step'] == 5

        pm.check_result('wait_ticks', {'ok': True})
        scan = pm.scan(tmp_path)
        assert scan['passed'] is True
    finally:
        pm.STATE.update(marker=None, tagged={}, boundary_checked=0, boundary_hits=[])


@pytest.mark.parametrize('stamps,direct_impulses,expected_dedup,available', [
    ([14], [], 0, True),
    ([14], [1], 1, True),
    ([14, 14], [1], 1, True),
    ([14], [2], 0, True),
    ([13, None], [1, 1], 0, True),
    ([14, 14], [1, None], 1, False),
])
def test_contact_callback_reconciliation(stamps, direct_impulses, expected_dedup, available):
    from collections import Counter
    from io import StringIO
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ora-b601-pickup'))
    from drive_diagnostics import DriveDiagnostics

    def header(offset, stamp=None):
        return SimpleNamespace(actor0='/env/rigid/block/a', actor1='/env/Table/top',
                               collider0='/a/c', collider1='/table/c', contact_data_offset=offset,
                               num_contact_data=1, contact_event_physics_step=stamp)

    def point(impulse):
        return SimpleNamespace(impulse=[0, 0, impulse], separation=0., normal=[0, 0, 1], position=[0, 0, 0])

    diag = DriveDiagnostics.__new__(DriveDiagnostics)
    diag.session = SimpleNamespace(_clock=lambda: 14)
    diag.context = {'action_id': 'hold'}
    diag.task = 'stack_blocks'
    diag.stream, diag.source_stream = StringIO(), StringIO()
    diag.totals = {'callback': Counter(), 'current_step_buffer': Counter()}
    diag._defer_non_robot_callback = True
    diag._deferred_callback_rows = []
    diag._record_reports([header(i, stamp) for i, stamp in enumerate(stamps)], [point(1)] * len(stamps))
    diag.interface = SimpleNamespace(get_contact_report=lambda: (
        [header(i) for i in range(len(direct_impulses))], [point(v) for v in direct_impulses if v is not None]))
    written = Counter()
    assert diag.sample_buffer(13, 14, written=written) is available
    diag._flush_deferred_callbacks(written)
    assert diag.totals['callback']['deduped_to_source_buffer'] == expected_dedup
    retained = list(map(json.loads, diag.stream.getvalue().splitlines()))
    assert len(retained) == len(stamps) - expected_dedup
    assert all(r['contact_event_physics_step'] is None and r['callback_delivery_physics_clock'] == 14 for r in retained)

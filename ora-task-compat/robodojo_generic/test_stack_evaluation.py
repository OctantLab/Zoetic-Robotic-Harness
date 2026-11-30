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
    from drive_diagnostics import DriveDiagnostics, retain_pair
    assert retain_pair('stack_blocks', ('/env/rigid/block/a', '/env/Table/top'))
    assert retain_pair('stack_blocks', ('/env/rigid/block/a', '/env/rigid/block/b'))
    assert retain_pair('deposit_coin', ('/env/rigid/coin/a', '/env/geometry/piggy_bank/b'))
    assert retain_pair('play_Xylophone', ('/env/rigid/mallet/a', '/env/geometry/xylophone/b'))
    assert not retain_pair('stack_blocks', ('/env/background/a', '/env/background/b'))
    assert retain_pair('stack_blocks', ('/env/robot0/link1', '/env/background/b'))
    diag = DriveDiagnostics.__new__(DriveDiagnostics)
    diag.totals = {'current_step_buffer': Counter()}
    diag.interface = None
    diag.source_stream = StringIO()
    diag.sample_buffer(10, 13)
    diag.sample_buffer(13, 14)
    assert all(not item['available'] for item in map(json.loads, diag.source_stream.getvalue().splitlines()))
    assert diag.totals['current_step_buffer']['unavailable_steps'] == 2

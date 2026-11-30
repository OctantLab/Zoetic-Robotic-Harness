"""M10/M11 deployment-shaped task, release and functional-slot regressions."""
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from zoetic.evaluator import check_mesh_penetration
from zoetic.task_physics import ARMS, BLOCKS, TaskContacts, task_evidence


def test_stack_release_carry_withdraw_drop_and_evidence_gaps():
    collector=TaskContacts("stack_blocks",{}, {})
    columns=["step_idx","action_phase","left_gripper","right_gripper"]
    columns += [f"{name}__{c}" for name in BLOCKS for c in "xyz"]
    columns += [f"{arm}_tcp_{c}" for arm in ARMS for c in "xyz"] + collector.columns
    idx={c:i for i,c in enumerate(columns)}
    rows=np.zeros((800,len(columns)),dtype=float)
    rows[:,idx["step_idx"]]=np.arange(800)
    rows[500:,idx["action_phase"]]=1
    rows[:,idx["right_gripper"]]=1
    rows[:520,idx["left_gripper"]]=1
    rows[560:,idx["left_gripper"]]=1
    for i,name in enumerate(BLOCKS):
        rows[:,idx[f"{name}__z"]]=.82+.04*i
    rows[:550,idx["block_2__x"]]=-.050
    rows[520:555,idx["left:block_2:finger_impulse_Ns"]]=.003
    rows[:,idx["left_tcp_z"]]=.9
    rows[570:,idx["left_tcp_z"]]=.93
    for a,b in (("table","block_0"),("block_0","block_1"),("block_1","block_2")):
        rows[600:,idx[f"{a}:{b}:impulse_z_Ns"]]=.001
    mesh={"pairs":[{"objects":list(pair),"triangle_surface_distance_mm":.1}
                   for pair in zip(BLOCKS,BLOCKS[1:])]}
    def result(data):
        return task_evidence("stack_blocks",data,columns,{},mesh)
    report=result(rows)
    assert json.loads(json.dumps(report))["passed"] is True
    assert report["release_step"]==555 and report["withdrawal_step"]==570
    assert report["action_sample_count"]==300 and report["support_ratio"]==1
    drop=rows.copy()
    drop[785:,idx["block_2__z"]]-=.006
    assert result(drop)["passed"] is False
    suspended=rows.copy()
    suspended[:,idx["block_1:block_2:impulse_z_Ns"]]=0
    assert result(suspended)["passed"] is None
    held=rows.copy()
    held[:,idx["right:block_2:finger_impulse_Ns"]]=.2
    assert result(held)["passed"] is False
    closed=rows.copy()
    closed[:,idx["left_gripper"]]=0
    assert result(closed)["release"] is None
    assert result(np.delete(rows,558,axis=0))["release"] is None
    assert result(rows[:575])["position_stable"] is None


def cell_surface(x,y,z,omit=()):
    axes=[x,y,z]
    points=[]
    faces=[]
    indices={}
    cells=set(product(*(range(len(axis)-1) for axis in axes)))-set(omit)
    for cell in sorted(cells):
        for axis,sign in product(range(3),(-1,1)):
            other=list(cell)
            other[axis]+=sign
            if tuple(other) in cells:
                continue
            corners=[]
            for u,v in ((0,0),(1,0),(1,1),(0,1)):
                p=list(cell)
                p[axis]+=int(sign>0)
                p[(axis+1)%3]+=u
                p[(axis+2)%3]+=v
                vertex=tuple(axes[d][p[d]] for d in range(3))
                if vertex not in indices:
                    indices[vertex]=len(points)
                    points.append(vertex)
                corners.append(indices[vertex])
            if sign<0:
                corners.reverse()
            a,b,c,d=corners
            faces.extend([[a,b,c],[a,c,d]])
    return {"vertices":points,"faces":faces,"scale_to_mm":1.}


@pytest.mark.parametrize("width",[20,30])
def test_functional_slot_remains_open(width):
    axis=[-50,-width/2,width/2,50]
    block=cell_surface(axis,axis,[0,50,100],omit=[(1,1,1)])
    probe=cell_surface([-4,4],[-4,4],[-4,4])
    for z,expected_depth,expected_gap in [(80,0,width/2-4),(48,6,0),(120,0,None)]:
        measured=check_mesh_penetration({"body":block,"probe":{**probe,"position_m":[0.,0.,z/1000]}})
        assert measured["geometry"]["body"]=="visible_triangles"
        assert measured["max_penetration_mm"]==pytest.approx(expected_depth,abs=.001)
        assert measured["passed"] is (expected_depth==0)
        if expected_gap is not None:
            assert measured["pairs"][0]["triangle_surface_distance_mm"]==pytest.approx(expected_gap,abs=.001)

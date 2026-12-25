"""Regression tests for ZRH v2.0.0 M10 nested-RigidBody contact-report guard and M11 mesh collector."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

from zoetic.evaluator import collect_scene_visible_meshes


class _FakeAttr:
    def __init__(self, val=None):
        self.val = val

    def Set(self, v):
        self.val = v

    def Get(self):
        return self.val


class _FakePrim:
    def __init__(self, path: str, apis=(), children=(), is_mesh: bool = False):
        self._path = path
        self._apis = set(apis)
        self._children = list(children)
        self._is_mesh = is_mesh
        self._parent = None
        for ch in self._children:
            ch._parent = self

    def GetPath(self):
        return self._path

    def GetParent(self):
        return self._parent

    def IsValid(self):
        return True

    def HasAPI(self, api):
        return api in self._apis

    def IsA(self, cls):
        return self._is_mesh and getattr(cls, "__name__", "") == "_MeshCls"


def _prim_range_factory():
    class _Iter:
        def __init__(self, root):
            self._stack = [root]
            self._last = None

        def __iter__(self):
            return self

        def __next__(self):
            if not self._stack:
                raise StopIteration
            cur = self._stack.pop(0)
            self._last = cur
            self._stack = list(cur._children) + self._stack
            return cur

        def PruneChildren(self):
            if self._last is not None:
                n = len(self._last._children)
                self._stack = self._stack[n:]

    return _Iter


def test_create_with_task_contact_report_and_evaluator_skip_nested_rigid_children(monkeypatch) -> None:
    class _RigidBodyAPI:
        pass

    class _MeshCls:
        def __init__(self, _p):
            pass

        def GetPointsAttr(self):
            return _FakeAttr([(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0)])

        def GetFaceVertexCountsAttr(self):
            return _FakeAttr([3])

        def GetFaceVertexIndicesAttr(self):
            return _FakeAttr([0, 1, 2])

    class _ContactReportAPI:
        applied: list[str] = []

        @classmethod
        def Apply(cls, prim):
            cls.applied.append(prim.GetPath())
            return SimpleNamespace(CreateThresholdAttr=lambda: _FakeAttr())

    # Rigid object (e.g. wuliangye bottle or socket) with malformed nested child RigidBodyAPI + visible mesh
    nested_child = _FakePrim("/World/envs/env_0/rigid/wuliangye/wuliangye_0_1/World/Aligned/mesh", apis={_RigidBodyAPI}, is_mesh=True)
    rigid_root = _FakePrim("/World/envs/env_0/rigid/wuliangye/wuliangye_0_1", apis={_RigidBodyAPI}, children=[nested_child])

    # Dynamic multi-body object (e.g. conveyor) with non-rigid root and child RigidBodyAPI links (plus a nested artifact)
    nested_sub = _FakePrim("/World/envs/env_0/dynamic/conveyor/belt/sub", apis={_RigidBodyAPI})
    dyn_link = _FakePrim("/World/envs/env_0/dynamic/conveyor/belt", apis={_RigidBodyAPI}, children=[nested_sub], is_mesh=True)
    dyn_root = _FakePrim("/World/envs/env_0/dynamic/conveyor", apis=set(), children=[dyn_link])

    prims = {p.GetPath(): p for p in (rigid_root, nested_child, dyn_root, dyn_link, nested_sub)}

    PrimRange = _prim_range_factory()
    fake_usd = SimpleNamespace(PrimRange=lambda root, *_a: PrimRange(root), TraverseInstanceProxies=lambda: None)
    fake_usd_physics = SimpleNamespace(RigidBodyAPI=_RigidBodyAPI)
    fake_usd_geom = SimpleNamespace(
        XformCache=lambda: SimpleNamespace(GetLocalToWorldTransform=lambda _p: np.eye(4)),
        GetStageMetersPerUnit=lambda _s: 1.0,
        Mesh=_MeshCls,
        Imageable=lambda _p: SimpleNamespace(ComputeVisibility=lambda: "visible", ComputePurpose=lambda: "render"),
    )
    fake_pxr = SimpleNamespace(
        Usd=fake_usd,
        UsdPhysics=fake_usd_physics,
        UsdGeom=fake_usd_geom,
        PhysxSchema=SimpleNamespace(PhysxContactReportAPI=_ContactReportAPI),
    )
    fake_stage = SimpleNamespace(GetPrimAtPath=lambda p: prims.get(p))
    fake_omni_usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: fake_stage))

    # 1. Verify contact-report registration logic mirrors sim_robodojo.py invariant
    for phys_type, root in (("rigid", rigid_root), ("dynamic", dyn_root)):
        if phys_type == "rigid" or root.HasAPI(_RigidBodyAPI):
            _ContactReportAPI.Apply(root)
        else:
            it = iter(PrimRange(root))
            for child in it:
                if child != root and child.HasAPI(_RigidBodyAPI):
                    _ContactReportAPI.Apply(child)
                    it.PruneChildren()

    assert _ContactReportAPI.applied == [
        "/World/envs/env_0/rigid/wuliangye/wuliangye_0_1",
        "/World/envs/env_0/dynamic/conveyor/belt",
    ]
    assert nested_child.GetPath() not in _ContactReportAPI.applied
    assert nested_sub.GetPath() not in _ContactReportAPI.applied

    # 2. Verify evaluator.collect_scene_visible_meshes does NOT query SimulationManager for rigid_root's nested child,
    #    and DOES query SimulationManager for dyn_link (pruning nested_sub)
    queried_views: list[str] = []

    class _FakeSim:
        def create_rigid_body_view(self, path: str):
            queried_views.append(path)
            return SimpleNamespace(count=1, prim_paths=[path], get_transforms=lambda: np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]))

    monkeypatch.setitem(sys.modules, "pxr", fake_pxr)
    monkeypatch.setitem(sys.modules, "omni", SimpleNamespace(usd=fake_omni_usd))
    monkeypatch.setitem(sys.modules, "omni.usd", fake_omni_usd)
    monkeypatch.setitem(
        sys.modules,
        "isaacsim.core.simulation_manager",
        SimpleNamespace(SimulationManager=SimpleNamespace(get_physics_sim_view=lambda: _FakeSim())),
    )

    lm = SimpleNamespace(
        object_records_by_type={
            "rigid": SimpleNamespace(layout_records_by_env=[[{"label": "bottle", "prim_path": rigid_root.GetPath()}]]),
            "dynamic": SimpleNamespace(layout_records_by_env=[[{"label": "conv", "prim_path": dyn_root.GetPath()}]]),
        },
        get_instance_name=lambda _e, lbl: lbl + "_inst",
        get_instance_pose=lambda _e, label: (np.array([0.0, 0.0, 0.8]), np.array([1.0, 0.0, 0.0, 0.0])),
        instance_type_by_env=[{"bottle_inst": "rigid", "conv_inst": "dynamic"}],
        scene_manager=SimpleNamespace(env_origins=[np.array([0.0, 0.0, 0.0])]),
    )
    env = SimpleNamespace(scene_manager=SimpleNamespace(layout_manager=lm))
    missing: dict[str, str] = {}
    res = collect_scene_visible_meshes(env, missing=missing)
    assert missing == {}
    assert "bottle" in res and "conv" in res
    assert queried_views == [dyn_link.GetPath()]

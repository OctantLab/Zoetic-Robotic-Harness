"""Offline unit tests for B601 spawn_with_private_contact_reports PhysX collision setup."""
from pathlib import Path
import sys
import types

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


class _Attr:
    def __init__(self):
        self.value = None

    def Set(self, value):
        self.value = value


class _Rel:
    def __init__(self):
        self.targets = []

    def AddTarget(self, target):
        self.targets.append(target)


class _Prim:
    def __init__(self, path, apis=(), instance=False):
        self._path = path
        self._name = path.rsplit('/', 1)[-1]
        self._apis = set(apis)
        self._instance = instance
        self.children = []
        self.applied = {}

    def GetPath(self):
        return self._path

    def GetName(self):
        return self._name

    def HasAPI(self, api):
        return api in self._apis

    def IsInstance(self):
        return self._instance

    def SetInstanceable(self, value):
        self._instance = bool(value)


def _walk_visible(root):
    yield root
    if root.IsInstance():
        return
    for ch in root.children:
        yield from _walk_visible(ch)


def test_spawn_configures_convex_decomposition_and_filters_only_link3_link5(monkeypatch):
    import robot_adapter

    RigidBodyAPI = object()
    CollisionAPI = object()

    class _API:
        def __init__(self, prim, tag):
            self.prim = prim
            self.tag = tag
            prim.applied.setdefault(tag, {})

        @classmethod
        def Apply(cls, prim):
            return cls(prim, cls.__name__)

    class PhysxRigidBodyAPI(_API):
        def CreateDisableGravityAttr(self):
            return self.prim.applied[self.tag].setdefault('disable_gravity', _Attr())

    class PhysxContactReportAPI(_API):
        def CreateThresholdAttr(self):
            return self.prim.applied[self.tag].setdefault('threshold', _Attr())

    class MeshCollisionAPI(_API):
        def CreateApproximationAttr(self):
            return self.prim.applied[self.tag].setdefault('approximation', _Attr())

    class PhysxConvexDecompositionCollisionAPI(_API):
        def CreateShrinkWrapAttr(self):
            return self.prim.applied[self.tag].setdefault('shrink_wrap', _Attr())

        def CreateErrorPercentageAttr(self):
            return self.prim.applied[self.tag].setdefault('error_percentage', _Attr())

        def CreateMaxConvexHullsAttr(self):
            return self.prim.applied[self.tag].setdefault('max_convex_hulls', _Attr())

        def CreateVoxelResolutionAttr(self):
            return self.prim.applied[self.tag].setdefault('voxel_resolution', _Attr())

        def CreateMinThicknessAttr(self):
            return self.prim.applied[self.tag].setdefault('min_thickness', _Attr())

    class PhysxCollisionAPI(_API):
        def CreateRestOffsetAttr(self):
            return self.prim.applied[self.tag].setdefault('rest_offset', _Attr())

    class FilteredPairsAPI(_API):
        def CreateFilteredPairsRel(self):
            return self.prim.applied[self.tag].setdefault('filtered_pairs', _Rel())

    def build_arm(prefix):
        geom = _Prim(f'{prefix}/Geometry')
        nodes = {}
        for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6'):
            rb = _Prim(f'{prefix}/Geometry/{link}', apis=(RigidBodyAPI,))
            parent = _Prim(f'{prefix}/Geometry/{link}/{link}', instance=(link in ('link2', 'link3', 'link4', 'link5')))
            col = _Prim(f'{prefix}/Geometry/{link}/{link}/{link}', apis=(CollisionAPI,))
            parent.children.append(col)
            rb.children.append(parent)
            geom.children.append(rb)
            nodes[link] = (rb, parent, col)
        return geom, nodes

    root = _Prim('/World/Robot')
    left_geom, left = build_arm('/World/Robot/left')
    right_geom, right = build_arm('/World/Robot/right')
    root.children.extend([left_geom, right_geom])

    pxr_mod = types.ModuleType('pxr')
    pxr_mod.Usd = types.SimpleNamespace(PrimRange=lambda p: list(_walk_visible(p)))
    pxr_mod.UsdPhysics = types.SimpleNamespace(
        RigidBodyAPI=RigidBodyAPI,
        CollisionAPI=CollisionAPI,
        MeshCollisionAPI=MeshCollisionAPI,
        FilteredPairsAPI=FilteredPairsAPI,
    )
    pxr_mod.PhysxSchema = types.SimpleNamespace(
        PhysxRigidBodyAPI=PhysxRigidBodyAPI,
        PhysxContactReportAPI=PhysxContactReportAPI,
        PhysxConvexDecompositionCollisionAPI=PhysxConvexDecompositionCollisionAPI,
        PhysxCollisionAPI=PhysxCollisionAPI,
    )
    isaaclab_mod = types.ModuleType('isaaclab')
    isaaclab_sim_mod = types.ModuleType('isaaclab.sim')
    isaaclab_sim_mod.spawn_from_usd = lambda prim_path, cfg, **kw: root
    isaaclab_mod.sim = isaaclab_sim_mod

    monkeypatch.setitem(sys.modules, 'pxr', pxr_mod)
    monkeypatch.setitem(sys.modules, 'isaaclab', isaaclab_mod)
    monkeypatch.setitem(sys.modules, 'isaaclab.sim', isaaclab_sim_mod)

    out = robot_adapter.spawn_with_private_contact_reports('/World/Robot', object())
    assert out is root

    for arm in (left, right):
        for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6'):
            rb, parent, col = arm[link]
            assert rb.applied['PhysxRigidBodyAPI']['disable_gravity'].value is False
            assert rb.applied['PhysxContactReportAPI']['threshold'].value == 0.0
            if link in ('link2', 'link3', 'link4', 'link5'):
                assert parent.IsInstance() is False
                assert col.applied['MeshCollisionAPI']['approximation'].value == 'convexDecomposition'
                decomp = col.applied['PhysxConvexDecompositionCollisionAPI']
                assert decomp['shrink_wrap'].value is True
                assert decomp['error_percentage'].value == 1.0
                assert decomp['max_convex_hulls'].value == 64
                assert decomp['voxel_resolution'].value == 200000
                assert decomp['min_thickness'].value == 0.0002
                assert col.applied['PhysxCollisionAPI']['rest_offset'].value == 0.0
            else:
                assert 'MeshCollisionAPI' not in col.applied

        # Only link3 -> link5 filtered; never link2-link4 or link1-link3.
        assert arm['link3'][0].applied['FilteredPairsAPI']['filtered_pairs'].targets == [arm['link5'][0].GetPath()]
        assert 'FilteredPairsAPI' not in arm['link2'][0].applied
        assert 'FilteredPairsAPI' not in arm['link4'][0].applied
        assert 'FilteredPairsAPI' not in arm['link1'][0].applied

"""T2 step 8: the line executor registers with the backend as a motion strategy; the hook into the stock executor is set
in the backend. The reference is the routing function line_motion.install defined until v0.4.18, kept verbatim."""
import re
import types
from pathlib import Path

import pytest

import backend_isaac as B
import backend_protocol as P
import line_motion

HERE = Path(__file__).resolve().parent
sparse_motion = pytest.importorskip('ora.environment.backends.robodojo.sparse_motion')


@pytest.fixture
def stock(monkeypatch):
    calls = []
    def original(execution, targets, interactions):
        calls.append(('stock', execution.action['action'], tuple(execution.arms))); return 'stock-result'
    monkeypatch.setattr(sparse_motion, '_execute_pose_targets', original)
    monkeypatch.setattr(sparse_motion, '_rehearsal_line_installed', False, raising=False)
    return calls, original


def session_with_backend():
    session = types.SimpleNamespace(config={}, table_plane=None)
    session.backend = B.IsaacRobodojoBackend(session)
    return session


def old_install(session, config, execute):
    """line_motion.install as it was (routing part), verbatim."""
    if getattr(sparse_motion, '_rehearsal_line_installed', False):
        return {'installed': True, 'already': True, 'table_plane': getattr(session, 'table_plane', None)}
    original = sparse_motion._execute_pose_targets
    def routed(execution, targets, interactions):
        if execution.session is session and execution.action['action'] == 'move_pose' and len(execution.arms) == 1 \
                and len(set(interactions.values())) == 1:
            return execute(execution, targets, interactions, original, config)
        return original(execution, targets, interactions)
    sparse_motion._execute_pose_targets = routed; sparse_motion._rehearsal_line_installed = True
    return {'installed': True}


CASES = [('move_pose', ['left'], {'left': 'precision'}, True), ('move_pose', ['left', 'right'], {'left': 'precision', 'right': 'precision'}, True),
         ('move_pose', ['left'], {'left': 'precision', 'right': 'free_space'}, True), ('recover_pose', ['left'], {'left': 'free_space'}, True),
         ('move_pose', ['right'], {'right': 'free_space'}, False)]


def routed_results(install, monkeypatch, stock):
    calls, original = stock; session = session_with_backend(); other = session_with_backend(); seen = []
    def execute(execution, targets, interactions, stock_fn, config):
        seen.append(('line', tuple(execution.arms), stock_fn is original, config)); return 'line-result'
    monkeypatch.setattr(line_motion, 'execute', execute)
    monkeypatch.setitem(__import__('sys').modules, 'workstation', types.SimpleNamespace(resolve=lambda s: {'table_top_z_m': .765, 'source': 'unit'}))
    first = install(session, {'symmetric_jaw': True}, execute); second = install(session, {'symmetric_jaw': True}, execute)
    out = []
    for action, arms, interactions, own in CASES:
        execution = types.SimpleNamespace(session=session if own else other, action={'action': action}, arms=arms)
        out.append(sparse_motion._execute_pose_targets(execution, {a: [0]*7 for a in arms}, interactions))
    return out, seen, list(calls), bool(first.get('already')), bool(second.get('already'))


def test_same_routing_as_the_hook_line_motion_set_itself(monkeypatch, stock):
    old = routed_results(lambda s, c, e: old_install(s, c, e), monkeypatch, stock)
    stock[0].clear(); monkeypatch.setattr(sparse_motion, '_execute_pose_targets', stock[1]); monkeypatch.setattr(sparse_motion, '_rehearsal_line_installed', False)
    new = routed_results(lambda s, c, e: line_motion.install(s, c), monkeypatch, stock)
    assert new == old
    out, seen, calls, first_already, second_already = new
    assert out == ['line-result', 'stock-result', 'stock-result', 'stock-result', 'stock-result']
    assert seen == [('line', ('left',), True, {'symmetric_jaw': True})] and len(calls) == 4 and (first_already, second_already) == (False, True)


def test_install_resolves_the_table_plane_and_reports_as_before(monkeypatch, stock):
    session = session_with_backend()
    monkeypatch.setitem(__import__('sys').modules, 'workstation', types.SimpleNamespace(resolve=lambda s: {'table_top_z_m': .765, 'source': 'unit'}))
    info = line_motion.install(session, {})
    assert info['installed'] is True and info['table_plane'] == {'table_top_z_m': .765, 'source': 'unit'} and session.backend.motion.table_top_z_m == .765
    assert session.backend.pose_strategy_installed() and session.backend._pose_strategy == 'line'
    with pytest.raises(RuntimeError): session.backend.route_pose_targets('other', lambda *a: True, lambda *a: None)


def test_stock_executor_is_replaced_only_in_the_backend():
    hits = {p.name for p in HERE.glob('*.py') if not p.name.startswith('test_') and re.search(r'_execute_pose_targets\s*=|_rehearsal_line_installed', p.read_text())}
    assert hits == {'backend_isaac.py'}
    assert {'pose_strategy_installed', 'route_pose_targets'} <= set(P.POLICY_METHODS) and set(B.COVERAGE) == set(P.POLICY_METHODS)

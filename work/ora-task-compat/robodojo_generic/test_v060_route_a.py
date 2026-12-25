"""v0.6.0 Route A comprehensive unit & integration tests (M01/M02/M03/M05/M11/M12/M13)."""
import base64
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import types
import unittest.mock as mock

import numpy as np
from PIL import Image
import pytest
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNTIME = ROOT / 'work' / 'ora-codex-cli' / 'runtime'
TOOLS_DIR = HERE.parent / 'tools'
for p in (str(HERE), str(ROOT / 'work'), str(ROOT / 'ORA'), str(RUNTIME), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# 1. Cross-directory migration, AuditLog O(1) & sync, Image Cache, Skills mount
# ---------------------------------------------------------------------------

def test_no_b601_vision_control_references_in_robodojo_or_runtime():
    for folder in (HERE, RUNTIME):
        for py_file in folder.glob('*.py'):
            if py_file.name.startswith('test_'):
                continue
            text = py_file.read_text()
            assert 'b601-vision-control' not in text, py_file
            assert 'b601_vision_control' not in text, py_file


def test_runtime_run_access_and_executor_standalone(tmp_path):
    import executor as rt_executor
    import run_access as rt_run_access

    assert Path(rt_executor.__file__).resolve().parent == RUNTIME.resolve()
    assert Path(rt_run_access.__file__).resolve().parent == RUNTIME.resolve()
    root = tmp_path / 'pub'
    for d in rt_run_access.READ_ONLY + rt_run_access.WRITABLE:
        (root / d).mkdir(parents=True)
    args = rt_run_access.mount_args(root)
    assert '--ro-bind' in args and '--bind' in args
    assert hasattr(rt_executor, 'SandboxExecutor')


def test_audit_log_o1_tail_deferred_fsync_and_verify(tmp_path):
    import audit

    log = audit.AuditLog(tmp_path / 'audit')
    ctx = {'call_id': 'c1', 'episode_id': 'ep1'}
    for i in range(40):
        item = log.record('stream_chunk', f'chunk-{i}'.encode(), ctx)
        assert item['seq'] == i
    assert log._events_dirty is True
    assert len(log._unsynced_blobs) > 0
    # Regular synced event flushes unsynced blobs and resets _events_dirty.
    item_sync = log.record('response', b'{"ok":true}', ctx)
    assert item_sync['seq'] == 40
    assert log._events_dirty is False
    assert len(log._unsynced_blobs) == 0

    # New instance recovers tail state across >4 KiB event file using tail scan only.
    for i in range(41, 100):
        log.record('stream_chunk', f'pad-{i}-{"x"*80}'.encode(), ctx)
    log2 = audit.AuditLog(tmp_path / 'audit')
    nxt = log2.record('egress_intent', b'{"hello":1}', ctx)
    assert nxt['seq'] == 100
    assert nxt['previous'] == log._previous

    # External append forces _expected_size mismatch recovery.
    ext = log.record('stream_chunk', b'external-append', ctx)
    assert ext['seq'] == 101
    nxt2 = log2.record('response', b'after-ext', ctx)
    assert nxt2['seq'] == 102

    out = log2.verify()
    assert out['events'] == 103


def test_native_codex_image_validation_cache_and_skills_sandbox(tmp_path, monkeypatch):
    import native_codex

    buf = io.BytesIO()
    Image.new('RGB', (8, 8), (12, 34, 56)).save(buf, format='PNG')
    uri = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    body = json.dumps({'model': 'gpt-6-astra', 'input': [{'content': [{'type': 'input_image', 'image_url': uri}]}]}).encode()

    native_codex._VALIDATED_IMAGE_CACHE.clear()
    calls = 0
    orig_b64decode = native_codex.base64.b64decode

    def counted_decode(value, validate=False):
        nonlocal calls
        calls += 1
        return orig_b64decode(value, validate=validate)

    monkeypatch.setattr(native_codex.base64, 'b64decode', counted_decode)
    native_codex.validate_provider_request('POST', '/responses', body, 'gpt-6-astra')
    native_codex.validate_provider_request('POST', '/responses', body, 'gpt-6-astra')
    assert calls == 1

    bad_body = json.dumps({'model': 'gpt-6-astra', 'input': [{'content': [{'type': 'input_image', 'image_url': 'data:image/png;base64,not_valid_base64!!'}]}]}).encode()
    with pytest.raises(native_codex.NativeError):
        native_codex.validate_provider_request('POST', '/responses', bad_body, 'gpt-6-astra')

    # Sandbox mounting with vs without /lib/skills.py
    import run_access as rt_run_access

    def make_pub(base):
        base.mkdir()
        for sub in rt_run_access.READ_ONLY + rt_run_access.WRITABLE:
            (base / sub).mkdir(parents=True)
        return base

    pub = make_pub(tmp_path / 'public')
    ws = tmp_path / 'ws'
    ws.mkdir()
    sock = tmp_path / 'gw.sock'
    sock.write_text('')
    plain = native_codex.sandbox_command(ws, sock, 'tok', run_root=pub)
    assert '/lib/skills.py' not in plain
    assert '--symlink' in plain and 'usr/lib' in plain

    (pub / 'lib').mkdir()
    skills = pub / 'lib' / 'skills.py'
    skills.write_text('X = 1\n')
    mounted = native_codex.sandbox_command(ws, sock, 'tok', run_root=pub)
    assert '/lib/skills.py' in mounted
    pythonpaths = [mounted[i + 1] for i, tok in enumerate(mounted) if tok == 'PYTHONPATH']
    assert '/lib' in pythonpaths[-1]

    # Symlink skills.py is refused cleanly (never followed into /lib/skills.py)
    sym_pub = make_pub(tmp_path / 'sym_pub')
    (sym_pub / 'lib').mkdir(parents=True)
    (sym_pub / 'lib' / 'skills.py').symlink_to('/etc/passwd')
    sym_cmd = native_codex.sandbox_command(ws, sock, 'tok', run_root=sym_pub)
    assert '/lib/skills.py' not in sym_cmd


# ---------------------------------------------------------------------------
# 2. Atomic writes (O_TRUNC fuse2fs fix)
# ---------------------------------------------------------------------------

def test_atomic_writes_no_truncation_corruption(tmp_path):
    import formal_tools
    import isaac_storage
    import memory_modes
    import program_tools

    long_payload = '{"padding": "' + ('A' * 4096) + '"}\n'
    short_payload = '{"ok": 1}\n'
    targets = [
        ('isaac_text', lambda p, s: isaac_storage.atomic_write_text(p, s, mode=0o644), 0o644),
        ('isaac_bytes', lambda p, s: isaac_storage.atomic_write_bytes(p, s.encode(), mode=0o444), 0o444),
        ('program', program_tools._atomic_write_text, 0o644),
        ('formal', formal_tools._atomic_write_text, 0o644),
        ('memory', memory_modes._atomic_write_text, 0o644),
    ]
    for name, fn, expected_mode in targets:
        p = tmp_path / f'{name}.json'
        isaac_storage.atomic_write_text(p, long_payload)
        assert p.read_text() == long_payload
        fn(p, short_payload)
        assert p.read_text() == short_payload
        assert json.loads(p.read_text()) == {'ok': 1}
        assert stat.S_IMODE(p.stat().st_mode) == expected_mode
        assert not [x for x in tmp_path.glob(f'.{p.name}.*')]


# ---------------------------------------------------------------------------
# 3. formal_cli: WorkspaceSnapshot, OOM / session budget, capacity isolation, fingerprint
# ---------------------------------------------------------------------------

def test_workspace_snapshot_rollback_and_symlink_cleanup(tmp_path):
    import memory_modes

    run = tmp_path / 'run'
    public = tmp_path / 'public'
    (run / 'runtime').mkdir(parents=True)
    (public / 'work' / 'sub').mkdir(parents=True)
    (public / 'work' / 'keep.txt').write_text('before-attempt')
    (public / 'work' / 'sub' / 'nested.txt').write_text('nested-before')

    snap = memory_modes.WorkspaceSnapshot(run, public)
    with snap:
        (public / 'work' / 'keep.txt').write_text('corrupted-during-oom')
        (public / 'work' / 'rogue.txt').write_text('new')
        (public / 'work' / 'rogue.txt').chmod(0o444)
        (public / 'work' / 'link').symlink_to('/etc/hosts')
        (public / 'memory').mkdir()
        (public / 'memory' / 'dirty.json').write_text('{}')
        snap.restore()
        assert (public / 'work' / 'keep.txt').read_text() == 'before-attempt'
        assert (public / 'work' / 'sub' / 'nested.txt').read_text() == 'nested-before'
        assert not (public / 'work' / 'rogue.txt').exists()
        assert not (public / 'work' / 'link').exists()
        assert not (public / 'memory').exists()
    assert not snap.snap_root.exists()


def test_formal_cli_oom_budget_session_exhaustion_and_capacity_isolation(tmp_path, monkeypatch):
    import budget
    import formal_cli
    import native_codex

    run = tmp_path / 'run'
    public = tmp_path / 'public'
    (run / 'runtime').mkdir(parents=True)
    (public / 'work').mkdir(parents=True)
    (public / 'history').mkdir(parents=True)
    (public / 'work' / 'state.txt').write_text('clean')
    (run / 'request.json').write_text(json.dumps({'model': 'gpt-6-astra'}))

    # Stale event file from a previous round that had 'at capacity'.
    stale = public / 'history' / 'native-oldround-cli-events.jsonl'
    stale.write_text('selected model is at capacity\n')

    credited = []
    monkeypatch.setattr(budget, 'credit', lambda secs, reason: credited.append((secs, reason)))
    monkeypatch.setattr(formal_cli, 'initialize_imports', lambda: None)

    # 1) OOM retry rolls back /work, does NOT credit budget, uses monotonic seconds, and succeeds on attempt 2.
    attempts = []

    class FakeSessionOOM:
        def __init__(self, audit_dir, run_root=None, read_trace=None):
            self.audit_dir = Path(audit_dir)

        def run(self, job):
            idx = len(attempts)
            attempts.append((idx, (public / 'work' / 'state.txt').read_text(), job['system']))
            if idx == 0:
                (public / 'work' / 'state.txt').write_text('partial-oom-garbage')
                raise native_codex.NativeError('native_physical_memory_limit')
            return types.SimpleNamespace(output='{"ok":true}', message={'thread_id': 't1'})

    monkeypatch.setattr(native_codex, 'NativeCodexSession', FakeSessionOOM)
    out = formal_cli.call(run, public, 'prompt', system='sys', round_index=1)
    assert out['output'] == '{"ok":true}'
    assert attempts[0][1] == 'clean'
    assert attempts[1][1] == 'clean'
    assert 'cli memory guard' in attempts[1][2].lower()
    assert credited == []
    oom_rows = [json.loads(line) for line in (run / 'model-memory-limit-retries.jsonl').read_text().splitlines()]
    assert len(oom_rows) == 1 and oom_rows[0]['attempt_seconds'] >= 0.0

    # 2) Exceeding 2 OOMs raises directly instead of entering start_retries.
    attempts.clear()

    class AlwaysOOM:
        def __init__(self, *a, **kw): pass
        def run(self, job):
            attempts.append(1)
            raise native_codex.NativeError('native_physical_memory_limit')

    monkeypatch.setattr(native_codex, 'NativeCodexSession', AlwaysOOM)
    with pytest.raises(native_codex.NativeError, match='native_physical_memory_limit'):
        formal_cli.call(run, public, 'prompt', system='sys', round_index=2)
    assert len(attempts) == 3
    assert credited == []

    # 3) session_budget_exhausted retries WITHOUT crediting budget; stale 'at capacity' file is ignored.
    attempts.clear()
    fail_log = run / 'model-cli-failure-retries.jsonl'
    if fail_log.exists():
        fail_log.unlink()

    class BudgetExhaustedThenOk:
        def __init__(self, audit_dir, run_root=None, read_trace=None):
            self.audit_dir = Path(audit_dir)

        def run(self, job):
            idx = len(attempts)
            attempts.append(idx)
            ev = public / 'history' / f'native-cur{idx}-cli-events.jsonl'
            ev.write_text('{"event":"session_request_limit"}\n')
            if idx == 0:
                raise native_codex.NativeError('cli_failed_no_output')
            return types.SimpleNamespace(output='ok', message={})

    monkeypatch.setattr(native_codex, 'NativeCodexSession', BudgetExhaustedThenOk)
    formal_cli.call(run, public, 'prompt', system='sys', round_index=3)
    assert not (run / 'model-capacity-retries.jsonl').exists()
    fail_rows = [json.loads(line) for line in fail_log.read_text().splitlines()]
    assert len(fail_rows) == 1 and fail_rows[0].get('reason') == 'session_budget_exhausted'
    assert credited == []


def test_fingerprint_coverage_and_cache():
    import formal_cli

    fb = formal_cli.fingerprint('b601')
    fx = formal_cli.fingerprint('arx_x5')
    for required in (
        str(ROOT / 'work/isaac_storage.py'),
        str(RUNTIME / 'run_access.py'),
        str(RUNTIME / 'executor.py'),
        str(RUNTIME / 'audit.py'),
        str(ROOT / 'ORA/ora/extensions/b601/descriptor.json'),
    ):
        assert required in fb, required
    assert str(ROOT / 'ORA/ora/policy/embodiments/arx-x5/descriptor-public-geometry-v5.json') in fx
    assert any('/Assets/Robots/x5/' in k and k.lower().endswith(('.stl', '.dae', '.obj')) for k in fx) or any('X5A.urdf' in k for k in fx)
    assert not any('b601-vision-control' in k for k in formal_cli.fingerprint(None))
    # Ensure _SHA_CACHE populated for codex binary
    codex_path = Path('/usr/lib/chatgpt/resources/codex')
    st = codex_path.stat()
    assert (str(codex_path), st.st_mtime_ns, st.st_size) in formal_cli._SHA_CACHE


# ---------------------------------------------------------------------------
# 4. launch_formal, acceptance_checks, robot_profile, classify_evaluation, formal_worker
# ---------------------------------------------------------------------------

def test_launch_formal_defaults_reach_map_and_fail_closed_robot_design(tmp_path, monkeypatch):
    # This launcher fixture inspects option parsing only. Registration is tested against an isolated registry.
    import collection_v1
    monkeypatch.setattr(collection_v1, "start", lambda *args, **kwargs: None)
    import formal_cli
    import gpu_lease
    import isaac_storage
    import launch_formal

    monkeypatch.setattr(gpu_lease, 'LOCK_PATH', tmp_path / 'gpu.lock')
    monkeypatch.setattr(gpu_lease, 'memory', lambda: {'total_MiB': 32000, 'used_MiB': 0, 'free_MiB': 32000})

    def run_parse(argv, fake_run):
        captured = {}
        monkeypatch.setattr(launch_formal, 'ensure_storage', lambda: fake_run.parent)
        monkeypatch.setattr(launch_formal, 'new_run', lambda *a, **kw: fake_run)
        monkeypatch.setattr(launch_formal, 'ipc_directory', lambda *a: fake_run / 'ipc')
        monkeypatch.setattr(launch_formal, 'mount_info', lambda *a: {'target': str(fake_run), 'fstype': 'ext4'})
        monkeypatch.setattr(launch_formal, 'verify_libraries', lambda *a: {'ok': True})
        monkeypatch.setattr(launch_formal, 'worker_environment', lambda e: dict(e))
        monkeypatch.setattr(launch_formal, 'save', lambda p, v: captured.setdefault(Path(p).name, v))
        monkeypatch.setattr(launch_formal.subprocess, 'check_output', lambda *a, **kw: b'')
        monkeypatch.setattr(launch_formal.subprocess, 'call', lambda *a, **kw: 0)
        monkeypatch.setattr(sys, 'argv', ['launch_formal.py'] + argv)
        code = launch_formal.main()
        return code, captured

    # The production parser checks a model and robot credential even for a direct start.
    # This parser fixture supplies a test-only fingerprint in its own temporary directory.
    monkeypatch.setattr(formal_cli, 'fingerprint', lambda robot: {'fixture-robot-design': 'fixture-digest'})
    credential = tmp_path / 'parser-qualification.json'
    credential.write_text(json.dumps({'passed': True, 'model': 'gpt-6.2-astra', 'robot_design': 'b601',
                                      'fingerprint': formal_cli.fingerprint('b601')}))
    # 1) Default formal -> skill_mode == 'atomic' and no standalone scene trial.
    r1 = tmp_path / 'r1'; r1.mkdir(parents=True)
    code, cap = run_parse(['--mode', 'formal', '--task', 'stack_blocks', '--layout-id', '0',
                           '--qualification', str(credential), '--model-backends', 'disabled'], r1)
    assert code == 0
    assert cap['config.json']['skill_mode'] == 'atomic'
    assert cap['config.json']['direct_scene_start'] is True
    assert cap['request.json']['skill_mode'] == 'atomic'

    # 2) Default acceptance -> skill_mode == 'legacy_composite' and reach_map_tool == True
    r2 = tmp_path / 'r2'; r2.mkdir(parents=True)
    code, cap = run_parse(['--mode', 'acceptance', '--task', 'stack_blocks', '--layout-id', '0', '--model-backends', 'disabled'], r2)
    assert code == 0
    assert cap['config.json']['skill_mode'] == 'legacy_composite'
    assert cap['config.json']['reach_map_tool'] is True

    # 3) Missing robot_design in qualification proof under strict mode -> fail-closed ValueError
    r3 = tmp_path / 'r3'; r3.mkdir(parents=True)
    q = tmp_path / 'qual.json'
    q.write_text(json.dumps({'passed': True, 'model': 'gpt-6.2-astra', 'fingerprint': formal_cli.fingerprint('b601')}))
    m = tmp_path / 'mech.json'
    m.write_text(json.dumps({'passed': True, 'fingerprint': formal_cli.fingerprint('b601')}))
    with pytest.raises(ValueError, match='robot_design'):
        run_parse([
            '--mode', 'formal', '--admission-mode', 'strict', '--task', 'stack_blocks', '--layout-id', '0', '--model-backends', 'disabled',
            '--qualification', str(q), '--mechanism', str(m),
        ], r3)


def test_acceptance_checks_works_without_scene_read_tool(tmp_path, monkeypatch):
    import acceptance_checks
    import truth_tools

    fake_truth = {
        'objects': [{'label': 'block_0', 'type': 'rigid', 'position_m': [0.1, 0.2, 0.8]}],
        'table': {'height': 0.77},
    }
    monkeypatch.setattr(truth_tools, 'scene_truth', lambda session, args, host_bench=False: fake_truth if host_bench else {'refused': True})

    class FakeRegistry:
        def definition(self, name):
            return None  # scene_read NOT offered!

    class FakeTools:
        registry = FakeRegistry()
        profile = types.SimpleNamespace(fingertip=0.0)
        def project(self, v):
            return v
        def invoke(self, name, args):
            raise AssertionError(f'should not invoke disabled {name}')

    checks, h = acceptance_checks.helpers(tmp_path, types.SimpleNamespace(), None, FakeTools(), None, None)
    assert 'block_0' in h['truth']()
    assert h['scene_read']()['table']['height'] == 0.77


def test_robot_profile_verify_against_ora_real_and_mismatch(tmp_path):
    import robot_profile

    b601 = robot_profile.load('b601').verify_against_ora()
    assert b601['passed'] is True
    assert b601['reference_parameters_present'] is False
    assert set(b601['missing_reference_parameters']) == {
        'pad_approach_interval_m', 'contact_center_distance_m', 'nominal_maximum_aperture_m',
    }
    fields = {c['field']: c for c in b601['checks']}
    assert fields['jaw_opening_axes']['match'] is True
    assert fields['finger_distal_tip_m']['match'] is True

    bad_profile = robot_profile.Profile(dict(robot_profile.load('b601'), fingertip_offset_m=0.05))
    bad_res = bad_profile.verify_against_ora()
    assert bad_res['passed'] is False
    assert next(c for c in bad_res['checks'] if c['field'] == 'finger_distal_tip_m')['match'] is False

    x5 = robot_profile.load('arx_x5').verify_against_ora()
    assert x5['passed'] is True and x5['reference_parameters_present'] is True


def test_classify_evaluation_rejects_wall_and_floor_intersections():
    import classify_evaluation
    from test_classify_evaluation import GeometryTest, placement

    GeometryTest.setUpClass()
    # Flush touch on inner_floor z=2.0 -> consistent, visible_shell_intersection False
    ok = classify_evaluation.inspect_item(GeometryTest.item, placement(0, 0, 2.0), GeometryTest.basket, placement(0, 0, 0))
    assert ok['visible_shell_intersection'] is False
    assert ok['status'] == 'consistent'

    # Crossing inner_floor z=1.5 -> visible_shell_intersection True -> NOT consistent ('uncertain')
    floor_cross = classify_evaluation.inspect_item(GeometryTest.item, placement(0, 0, 1.5), GeometryTest.basket, placement(0, 0, 0))
    assert floor_cross['visible_shell_intersection'] is True
    assert floor_cross['status'] == 'uncertain'

    # Crossing basket side wall x=43 -> visible_shell_intersection True -> NOT consistent ('uncertain')
    wall_cross = classify_evaluation.inspect_item(GeometryTest.item, placement(43, 0, 5.0), GeometryTest.basket, placement(0, 0, 0))
    assert wall_cross['visible_shell_intersection'] is True
    assert wall_cross['status'] == 'uncertain'


def test_formal_worker_headless_skips_idle_pump_and_fast_exit():
    import ast
    import formal_worker

    text = Path(formal_worker.__file__).read_text()
    assert "if not _headless:session.backend.idle_pump(None)" in text
    assert 'process_exit_fast_teardown' in text
    tree = ast.parse(text)
    close_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'close' and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'session'
    ]
    assert close_calls == []


# ---------------------------------------------------------------------------
# 5. skill_mode (atomic vs legacy_composite), /lib/skills.py, lazy publish, >64KiB pipe
# ---------------------------------------------------------------------------

def _fake_task_tools_env(tmp_path, monkeypatch, *, skill_mode='atomic', toolset='composite',
                         program_tool=True, scripted=False, thin_object_tools=True):
    import backend_fake
    import formal_tools
    import ora_tool_runtime
    import robot_profile

    run = tmp_path / 'run'
    public = tmp_path / 'public'
    obs_dir = run / 'private-observations' / 'obs-000001'
    for d in (run, public, obs_dir / 'head'):
        d.mkdir(parents=True, exist_ok=True)
    (obs_dir / 'observation.json').write_text(json.dumps({'schema': 'ora-observation.v1', 'observation_id': 'obs-000001'}))
    (public / 'task').mkdir(parents=True, exist_ok=True)
    (public / 'task' / 'mission.json').write_text(json.dumps({'task': 'stack_blocks'}))

    cfg = {
        'task': 'stack_blocks',
        'robot': 'b601',
        'toolset': toolset,
        'program_tool': program_tool,
        'thin_object_tools': thin_object_tools,
        'reach_map_tool': True,
        'model_backends': 'disabled',
        'line_motion': True,
        'headless': True,
    }
    if skill_mode is not None:
        cfg['skill_mode'] = skill_mode

    publish_calls = []
    raw_obs = {
        'schema': 'ora-observation.v1',
        'observation_id': 'obs-000001',
        'cameras': {'head': {'files': {'rgb': {'path': '/observations/obs-000001/head/rgb.jpg'}}}},
    }

    class FakePublisher:
        def __init__(self, session):
            self.public = public
            self.session = session
            self.raw_names = {'obs-000001': 'obs-public-000001'}
            self.started = 0.0
            self.raw = (dict(raw_obs), obs_dir)
            self.current = dict(raw_obs, observation_id='obs-public-000001')

        def publish(self, feedback=None):
            publish_calls.append(feedback)
            oid = f'obs-{len(publish_calls) + 1:06d}'
            pub_oid = f'obs-public-{len(publish_calls) + 1:06d}'
            d = run / 'private-observations' / oid
            (d / 'head').mkdir(parents=True, exist_ok=True)
            obs = {'schema': 'ora-observation.v1', 'observation_id': oid,
                   'cameras': {'head': {'files': {'rgb': {'path': f'/observations/{oid}/head/rgb.jpg'}}}}}
            (d / 'observation.json').write_text(json.dumps(obs))
            self.raw = (obs, d)
            self.current = dict(obs, observation_id=pub_oid)
            self.raw_names[oid] = pub_oid
            self.session.last_observation_id = oid

    class FakeBackend:
        def __init__(self):
            from contextlib import nullcontext
            self.config = cfg
            self._step = 0
            self.motion = types.SimpleNamespace(slowed=lambda f: nullcontext())
            self._q = {'left': [0.0] * 6, 'right': [0.0] * 6}
            self._ee = {
                'left': {'pose_xyz_xyzw': [-0.2, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], 'gripper': 1.0, 'gripper_finger_qpos': [0.049, 0.049]},
                'right': {'pose_xyz_xyzw': [0.2, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], 'gripper': 1.0, 'gripper_finger_qpos': [0.049, 0.049]},
            }

        def has(self, cap):
            if cap == 'scripted_task_events':
                return scripted
            return True

        def task_instruction(self):
            return 'Stack the blocks.'

        def physics_step(self):
            return self._step

        def proprioception(self):
            return {'end_effectors': {k: dict(v) for k, v in self._ee.items()}}

        def kinematics(self):
            return types.SimpleNamespace(
                base_origin=lambda arm: [0.0, 0.0, 0.76],
                measured_joints=lambda arm: self._q[arm],
                self_model=lambda arm: types.SimpleNamespace(_hull_clearance=lambda q: 0.01),
            )

        def task_events(self):
            return types.SimpleNamespace(opponent_turns=lambda: 0, opponent_queue_len=lambda: 0)

    class FakeSession:
        def __init__(self):
            self.config = cfg
            self.backend = FakeBackend()
            self.is_terminal = False
            self.last_observation_id = 'obs-000001'
            self.observation_sequence = 1
            self.last_receipt = None

    class FakeChannel:
        def __init__(self, session):
            self.session = session

        def execute(self, action):
            assert action.get('observation_id') == self.session.last_observation_id, (
                f"action bound {action.get('observation_id')!r} != unconsumed {self.session.last_observation_id!r}"
            )
            self.session.last_observation_id = None
            self.session.backend._step += 5
            arm = next(iter((action.get('targets') or {'left': {}}).keys()))
            return {
                'action_id': 'act-1',
                'state': 'completed',
                'executed_physics_steps': 5,
                'result': {
                    'execution_status': 'reached',
                    'after': {arm: dict(self.session.backend._ee[arm])},
                },
            }

        def query(self, action_id):
            return {'action_id': action_id, 'state': 'completed'}

        def cancel(self, action_id):
            return {'action_id': action_id, 'state': 'cancelled'}

        def hold_measured(self, arms, gripper=False):
            return {'held': list(arms)}

    class FakeStore:
        def __init__(self):
            self.steps = 0

        def publish(self, **kw):
            self.steps += 1
            return {'step': self.steps, 'state_sha256': f'hash-{self.steps}'}

    class FakeRuntime:
        def __init__(self, control):
            self.control = control

        def definitions(self):
            props = {'targets': {'type': 'object'}}
            return [
                {'name': n, 'description': n, 'inputSchema': {'type': 'object', 'properties': props, 'additionalProperties': True}}
                for n in ('move_pose', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose', 'set_gripper')
            ] + [
                {'name': 'wait_ticks', 'description': 'wait', 'inputSchema': {'type': 'object', 'properties': {'ticks': {'type': 'integer'}}}},
                {'name': 'mark_point', 'description': 'mark', 'inputSchema': {'type': 'object', 'properties': {}}},
                {'name': 'observe', 'description': 'obs', 'inputSchema': {'type': 'object', 'properties': {}}},
                {'name': 'align_plan', 'description': 'align', 'inputSchema': {'type': 'object', 'properties': {}}},
            ]

        def invoke(self, name, arguments):
            if name in ('move_pose', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose', 'set_gripper', 'wait_ticks'):
                cur_obs = json.loads((Path(self.control) / 'current-observation.json').read_text())
                (Path(self.control) / 'submitted-action.json').write_text(json.dumps({
                    'name': name,
                    'observation_id': cur_obs['observation_id'],
                    'targets': arguments.get('targets', {'left': {}}),
                }))
                return {'accepted': True}
            return {'tool': name, 'ok': True}

    monkeypatch.setattr(ora_tool_runtime, 'policy_state_store', lambda *a, **kw: FakeStore())
    monkeypatch.setattr(ora_tool_runtime, 'build', lambda **kw: FakeRuntime(kw['control']))

    session = FakeSession()
    pub = FakePublisher(session)
    chan = FakeChannel(session)
    tools = formal_tools.TaskTools(run, pub, session, chan)
    return tools, pub, session, publish_calls


def test_skill_mode_atomic_vs_legacy_and_policy_prompt(tmp_path, monkeypatch):
    import formal_cli

    # 1) Omitted skill_mode -> legacy_composite fallback
    tools_omitted, pub0, _, _ = _fake_task_tools_env(tmp_path / 'omitted', monkeypatch, skill_mode=None)
    names0 = {d['name'] for d in tools_omitted.definitions()}
    assert {'grasp_and_verify', 'carry_to', 'place_and_release', 'surface_pinch'} <= names0
    assert not (pub0.public / 'lib' / 'skills.py').exists()

    # 2) Explicit atomic -> withdraws composites & surface_pinch, exposes atomics + run_program + /lib/skills.py
    tools_at, pub_at, _, _ = _fake_task_tools_env(tmp_path / 'atomic', monkeypatch, skill_mode='atomic', scripted=True)
    names_at = {d['name'] for d in tools_at.definitions()}
    assert not ({'grasp_and_verify', 'carry_to', 'place_and_release', 'surface_pinch', 'action_query', 'action_cancel'} & names_at)
    assert {'move_pose', 'move_to', 'set_gripper', 'wait_ticks', 'observe', 'reach_map', 'run_program', 'end_turn'} <= names_at
    assert (pub_at.public / 'lib' / 'skills.py').is_file()
    sys_at, _, _ = formal_cli.policy_input(tools_at.run, pub_at, tools_at, 0, [])
    assert '/lib/skills.py' in sys_at

    # 3) legacy_composite -> no /lib/skills.py, prompt excludes /lib/skills.py
    tools_leg, pub_leg, _, _ = _fake_task_tools_env(tmp_path / 'legacy', monkeypatch, skill_mode='legacy_composite', scripted=True)
    assert not (pub_leg.public / 'lib' / 'skills.py').exists()
    sys_leg, _, _ = formal_cli.policy_input(tools_leg.run, pub_leg, tools_leg, 0, [])
    assert '/lib/skills.py' not in sys_leg


def test_run_program_lazy_publish_skills_import_and_large_pipe(tmp_path, monkeypatch):
    import program_tools

    tools, pub, session, publish_calls = _fake_task_tools_env(tmp_path, monkeypatch, skill_mode='atomic')

    # Verify:
    # - `import skills` works inside bwrap (`-I -S -B`)
    # - `import numpy` fails cleanly (stdlib-only preserved)
    # - >64 KiB result payload returns cleanly over stdout
    # - Lazy publish suppresses intermediate camera publishes across moves, flushes once on VISUAL_TOOLS (`mark_point`), and once at exit
    src = """
import skills
try:
    import numpy
    np_ok = True
except ImportError:
    np_ok = False
tip = skills.controlled_to_fingertip([1.0, 2.0, 3.0, 0.0, 0.70710678, 0.0, 0.70710678], 0.15)
r1 = call('move_pose', {'targets': {'left': {}}})
r2 = call('move_pose', {'targets': {'left': {}}})
m = call('mark_point', {})
r3 = call('move_pose', {'targets': {'left': {}}})
result = {'np_ok': np_ok, 'tip': tip, 'big': 'Z' * 90000, 'm': m}
"""
    out = tools.invoke('run_program', {'purpose': 'test atomic + skills + lazy + 90KB stdout pipe', 'source': src})
    assert out['termination'] == 'completed', out
    assert 'truncated' in out['result']  # returned payload capped at RESULT_CHARS; untruncated final preserved in record.json
    rec = json.loads((tools.run / 'program-runs' / out['program_id'] / 'record.json').read_text())
    final_res = rec['final']['result']
    assert final_res['np_ok'] is False
    assert final_res['tip'] == pytest.approx([1.0, 2.0, 2.85])
    assert len(final_res['big']) == 90000
    # Exactly 2 full camera publishes for 3 moves + 1 visual tool:
    # (1) flush before mark_point (covering r1+r2), (2) flush on lazy_publish exit (covering r3).
    assert len(publish_calls) == 2

    # Direct bidirectional >64 KiB pipe test on _write_line + _read_line (selectors prevents deadlock when child writes >90KB before draining stdin).
    child_code = "import sys; sys.stdout.write('Y'*90000 + '\\n'); sys.stdout.flush(); data = sys.stdin.readline(); sys.stdout.write(str(len(data)) + '\\n'); sys.stdout.flush()"
    proc = subprocess.Popen([sys.executable, '-c', child_code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    proc._program_buffer = bytearray()
    big_in = json.dumps({'blob': 'X' * 90000})
    assert program_tools._write_line(proc, big_in, timeout=5.0) is True
    line1 = program_tools._read_line(proc, timeout=5.0)
    line2 = program_tools._read_line(proc, timeout=5.0)
    proc.wait(timeout=5.0)
    assert len(line1) == 90000 and int(line2) == len(big_in) + 1


def test_skills_lib_helpers_execute_cleanly_inside_run_program(tmp_path, monkeypatch):
    tools, pub, session, publish_calls = _fake_task_tools_env(tmp_path, monkeypatch, skill_mode='atomic')
    down_q = Rotation.from_euler('y', 90, degrees=True).as_quat().tolist()
    src = f"""
import skills
q = {down_q!r}
g = skills.approach_and_grasp(
    call, arm='left', pregrasp_xyz=[-0.2, 0.0, 0.92], grasp_xyz=[-0.2, 0.0, 0.82],
    orientation_xyzw=q, lift_xyz=[-0.2, 0.0, 0.95], settle_ticks=2,
)
c = skills.linear_carry(call, arm='left', waypoints_xyz=[[-0.1, 0.1, 0.95], [0.0, 0.1, 0.95]], settle_ticks=1)
p = skills.gentle_place(
    call, arm='left', preplace_xyz=[0.0, 0.1, 0.92], place_xyz=[0.0, 0.1, 0.80],
    retreat_xyz=[0.0, 0.1, 0.95], settle_ticks=1,
)
tri = skills.triangulate_rays([[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, -1.0, 0.0]])
result = {{
    'g_stop': g['stopped_stage'], 'c_segs': c['segments_executed'], 'p_open': p['opened'],
    'tri_pt': tri['point_world_m'], 'tri_sep': tri['max_ray_miss_m'],
}}
"""
    out = tools.invoke('run_program', {'purpose': 'exercise skills_lib in sandbox', 'source': src})
    assert out['termination'] == 'completed', out
    assert out['result']['g_stop'] is None
    assert out['result']['c_segs'] == 2
    assert out['result']['p_open'] is True
    assert out['result']['tri_pt'] == pytest.approx([2.0, 0.0, 0.0])
    assert out['result']['tri_sep'] == pytest.approx(0.0, abs=1e-9)
    assert len(publish_calls) == 1  # whole 13-call composite sequence triggered only 1 camera publish at end!


# ---------------------------------------------------------------------------
# 6. legacy_composite place_and_release 2 critical bug fixes
# ---------------------------------------------------------------------------

def test_legacy_composite_place_and_release_elbow_stall_and_slip_fixes(tmp_path, monkeypatch):
    import composite_tools

    # Bug 1: descent controller_stalled with elbow link3/link5 hull clearance <= 0.0 mm aborts WITHOUT opening jaws!
    down_q = Rotation.from_euler('y', 90, degrees=True).as_quat().tolist()  # local +X -> world -Z
    tools, pub, session, _ = _fake_task_tools_env(tmp_path / 'elbow', monkeypatch, skill_mode='legacy_composite')
    session.backend._ee['left']['pose_xyz_xyzw'] = [-0.2, 0.0, 0.90] + down_q
    session.backend._ee['left']['gripper_finger_qpos'] = [0.015, 0.015]
    session.backend._ee['left']['gripper'] = 0.30
    hull_gap = -0.0002
    held = []
    monkeypatch.setattr(tools.channel, 'hold_measured', lambda arms, gripper=False: held.append((list(arms), gripper)) or {'held': True})
    monkeypatch.setattr(tools.composite, '_elbow_hull_clearance_m', lambda arm: hull_gap)

    orig_exec = tools.channel.execute

    def stalled_descend(action):
        if action['name'] == 'move_pose' and action['targets']['left']['position_m'][2] < 0.89:
            return {'action_id': 'act-s', 'state': 'completed', 'executed_physics_steps': 3,
                    'result': {'execution_status': 'not_reached', 'failure_code': 'controller_stalled',
                               'after': {'left': dict(session.backend._ee['left'])}}}
        return orig_exec(action)

    monkeypatch.setattr(tools.channel, 'execute', stalled_descend)
    res_elbow = tools.invoke('place_and_release', {'arm': 'left', 'target_xy': [-0.2, 0.0], 'support_surface_z_m': 0.76})
    assert res_elbow['gripper_opened'] is False
    assert res_elbow['reason'] == 'elbow_self_collision_stalled'
    assert held and held[-1] == (['left'], False)

    # Bug 2a: thin_or_uncertain (sum = 0.0024 m between empty=0.0018 and holding=0.0030) drops to empty -> abort!
    tools2, _, sess2, _ = _fake_task_tools_env(tmp_path / 'thin', monkeypatch, skill_mode='legacy_composite')
    sess2.backend._ee['left']['pose_xyz_xyzw'] = [-0.2, 0.0, 0.90] + down_q
    sess2.backend._ee['left']['gripper_finger_qpos'] = [0.0012, 0.0012]  # sum=0.0024 -> thin_or_uncertain

    def drop_during_carry(action):
        if action['name'] == 'move_pose':
            sess2.backend._ee['left']['gripper_finger_qpos'] = [0.0004, 0.0004]  # sum=0.0008 -> empty
        return {'action_id': 'act-c', 'state': 'completed', 'executed_physics_steps': 5,
                'result': {'execution_status': 'reached', 'after': {'left': dict(sess2.backend._ee['left'])}}}

    monkeypatch.setattr(tools2.channel, 'execute', drop_during_carry)
    res_thin = tools2.invoke('place_and_release', {'arm': 'left', 'target_xy': [-0.2, 0.0], 'support_surface_z_m': 0.76})
    assert res_thin['gripper_opened'] is False
    assert res_thin['reason'].startswith('held_object_lost:')

    # Bug 2b: wide object (holding, finger_sum=0.04) slipped from latched drive target -> excess drops below unresisted_margin_m!
    tools3, _, sess3, _ = _fake_task_tools_env(tmp_path / 'latched', monkeypatch, skill_mode='legacy_composite')
    sess3.backend._ee['left']['pose_xyz_xyzw'] = [-0.2, 0.0, 0.90] + down_q
    sess3.backend._ee['left']['gripper_finger_qpos'] = [0.020, 0.020]  # still 'holding' throughout!
    sess3.backend._ee['left']['finger_excess_over_drive_target_m'] = 0.004  # >= 0.001 unresisted_margin_m

    def lose_resistance_during_carry(action):
        if action['name'] == 'move_pose':
            sess3.backend._ee['left']['finger_excess_over_drive_target_m'] = 0.0002  # < 0.001 margin
        return {'action_id': 'act-l', 'state': 'completed', 'executed_physics_steps': 5,
                'result': {'execution_status': 'reached', 'after': {'left': dict(sess3.backend._ee['left'])}}}

    monkeypatch.setattr(tools3.channel, 'execute', lose_resistance_during_carry)
    res_latched = tools3.invoke('place_and_release', {'arm': 'left', 'target_xy': [-0.2, 0.0], 'support_surface_z_m': 0.76})
    assert res_latched['gripper_opened'] is False
    assert res_latched['reason'] == 'held_object_lost:carry'


# ---------------------------------------------------------------------------
# 7. queue_runner Pairwise Lock & launch-status polling; comparison_table & report_one
# ---------------------------------------------------------------------------

def test_queue_runner_launch_status_poll_and_pairwise_lock(tmp_path):
    import queue_runner

    assert 'time.sleep(90)' not in Path(queue_runner.__file__).read_text()

    run_dir = tmp_path / 'formal-1234'
    run_dir.mkdir()
    (run_dir / 'launch-status.json').write_text(json.dumps({'state': 'running'}))
    proc = mock.MagicMock()
    proc.poll.return_value = None
    assert queue_runner.wait_launch_ready(run_dir, proc, timeout_s=1.0, poll_s=0.05) == 'running'

    # Pairwise Lock: mismatch catches divergent skill_mode; allow_vary='skill_mode' permits it cleanly.
    jobs = [
        'stack_blocks 0 --eval-seed 1 --model gpt-6-astra --skill-mode atomic',
        'stack_blocks 0 --eval-seed 1 --model gpt-6-astra --skill-mode legacy_composite',
    ]
    with pytest.raises(queue_runner.PairwiseLockError, match='skill_mode'):
        queue_runner.verify_pairwise_lock(jobs)
    assert queue_runner.verify_pairwise_lock(jobs, allow_vary='skill_mode') is True

    with pytest.raises(queue_runner.PairwiseLockError, match='eval_seed'):
        queue_runner.verify_pairwise_lock([
            'stack_blocks 0 --eval-seed 0 --skill-mode atomic',
            'stack_blocks 0 --eval-seed 1 --skill-mode legacy_composite',
        ], allow_vary='skill_mode')


def test_comparison_table_and_retest14_cover_all_7_physical_evaluators(tmp_path):
    import importlib.util
    import comparison_table

    readouts = {
        'insert_tubes': {'available': True, 'passed': True, 'tubes': {'t1': {'passed': True}, 't2': {'passed': False}}},
        'hang_mugs': {'available': True, 'geometry_count': 2, 'arms_home': True, 'final_task_condition': False, 'mugs': [{'label': 'm0', 'matched_hook_indices': [1], 'handle_height_m': 0.9, 'lifted': True, 'final_geometry_held': False}]},
        'pour_liquid_into_cup': {'available': True, 'total': 100, 'cup': 80, 'bottle': 15, 'outside_both': 5, 'unresolved': 0, 'cup_fraction_all': 0.8},
        'play_stacking_toy': {'available': True, 'status': 'measured', 'passed': True, 'geometry_threaded_count': 10, 'pieces': {f'p{i}': {'assigned_peg': 'peg0', 'threading_status': 'threaded', 'piece_base_surfaces': 'separated', 'peg_in_piece_hole': True, 'bottom_z_mm': 1.0, 'top_z_mm': 10.0, 'peg_tip_z_mm': 50.0} for i in range(10)}, 'piece_pairs': {}, 'crossing_pair_z_overlap_upper_bounds_mm': {}},
        'classify_objects': {'available': True, 'classification': 'consistent', 'category_basket_assignment': ['basket0', 'basket1', 'basket2'], 'possible_assignments': [['basket0', 'basket1', 'basket2']], 'per_item': {'cat0_0': {'basket0': {'status': 'consistent', 'reason': 'cavity_occupancy_and_near_basket_shell', 'cavity_footprint_fraction': 0.95, 'nearest_basket_shell_mm': 0.3, 'visible_shell_intersection': False}}}},
        'stack_blocks': {'available': True, 'bottom_to_top': ['block_0', 'block_1'], 'upright_condition': True, 'geometry_compatible': True, 'pairs': [{'lower': 'block_0', 'upper': 'block_1', 'surface_distance_mm': 0.1, 'surface_intersection': False, 'clears_upward_probe': True, 'first_intersecting_downward_probe_mm': 0.1, 'upper_center_over_lower_outline': True, 'geometry_compatible': True}], 'support': {'available': True, 'supported_each_step_with_open_grippers': True}},
        'fill_pen_holder': {'available': True, 'status': 'measured', 'passed': True, 'inside_mouth_count': 4, 'rim_z_mm': 100.0, 'pens': {f'target{i}': {'status': 'inside_mouth', 'pen_holder_surfaces': 'separated', 'low_z_mm': 20.0, 'high_z_mm': 140.0, 'depth_below_rim_mm': 80.0, 'aperture_margin_mm': 4.0} for i in range(4)}, 'pen_pairs': {}},
    }
    for task, payload in readouts.items():
        summary = comparison_table.physical_summary(task, payload)
        assert summary and summary['available'] is True, task

    # Check report_one.py handles all 7 physical evaluation sections cleanly if present on Test storage
    report_one_path = ROOT / '.isaac-test-data/work/ora-task-compat/_ops/retest14-20261129/report_one.py'
    if report_one_path.is_file():
        spec = importlib.util.spec_from_file_location('retest14_report_one', report_one_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for task, payload in readouts.items():
            lines = mod.physical_section(task, payload, 'link', tmp_path)
            joined = '\n'.join(lines)
            assert '当前终点的几何判定未知' not in joined, task
            assert 'M11 宿主私有评估与诊断' in joined, task


def test_common_gripper_dispatch_in_both_skill_packages(tmp_path, monkeypatch):
    from test_composite import World
    for mode in ('atomic', 'legacy_composite'):
        tools, _, _, _ = _fake_task_tools_env(tmp_path / mode, monkeypatch, skill_mode=mode)
        robot = World()
        monkeypatch.setattr(tools, '_invoke_inner', robot.act)
        open_left = {'targets': {'left': 'open'}}
        close_left = {'targets': {'left': 'close'}}
        tools._invoke_policy('set_gripper', open_left)
        assert tools._invoke_policy('set_gripper', open_left)['no_op']
        tools._invoke_policy('wait_ticks', {'ticks': 1})
        assert not tools._invoke_policy('set_gripper', open_left).get('no_op')
        robot.close_fails = True
        tools._invoke_policy('set_gripper', close_left)
        assert not tools._invoke_policy('set_gripper', close_left).get('no_op')
        assert len(robot.calls) == 5


def test_v061_harness_version_and_atomic_text_alignments(tmp_path, monkeypatch):
    import composite_tools
    import formal_tools
    import launch_formal
    import program_tools
    import prompt_mode

    assert (ROOT / 'work/HARNESS_VERSION').read_text() == '0.6.1\n'
    assert launch_formal.HARNESS_RELEASE == '0.6.1'

    old_clean = prompt_mode.CLEAN
    try:
        prompt_mode.CLEAN = False
        def_at = program_tools.definitions(formal_tools.definition, atomic=True)[0]['description']
        def_leg = program_tools.definitions(formal_tools.definition, atomic=False)[0]['description']
        assert 'check execution_status before continuing' in def_at
        assert 'reached / grip_state' not in def_at
        assert 'check execution_status / reached / grip_state before continuing' in def_leg

        note_prog_at = program_tools.notes(atomic=True)
        note_prog_leg = program_tools.notes(atomic=False)
        assert '(ok, execution_status, failure_code, action_state): primitive tools' in note_prog_at
        assert 'reached, grip_state, gripper_opened, retreated, remaining_m' not in note_prog_at
        assert '(ok, execution_status, failure_code, action_state, reached, grip_state, gripper_opened, retreated, remaining_m ...): primitive tools' in note_prog_leg

        note_comp_at = composite_tools.notes({'end_turn'}, line=True, atomic=True)
        assert 'Repeating an identical gripper command with no motion in between is a no_op.' in note_comp_at

        tools_at, _, _, _ = _fake_task_tools_env(tmp_path / 'at', monkeypatch, skill_mode='atomic')
        rp_def = next(d for d in tools_at.definitions() if d['name'] == 'run_program')
        assert 'check execution_status before continuing' in rp_def['description']
    finally:
        prompt_mode.CLEAN = old_clean


def test_atomic_and_legacy_composite_shared_primitive_parity(tmp_path, monkeypatch):
    import composite_tools
    import formal_worker
    import round_rules

    # Verify formal_worker wires guard_obj across composite and primitives.
    worker_src = Path(formal_worker.__file__).read_text()
    assert "getattr(tools,'composite',None) or getattr(tools,'primitives',None)" in worker_src

    results = {}
    for mode in ('atomic', 'legacy_composite'):
        tools, pub, session, publish_calls = _fake_task_tools_env(
            tmp_path / mode, monkeypatch, skill_mode=mode, scripted=True,
        )
        guard_obj = getattr(tools, 'composite', None) or getattr(tools, 'primitives', None)
        assert guard_obj is not None

        # (b) reach_map per-state cache + cap (REACH_PER_STATE_FAST=24 with line_motion=True) + reset on physical motion.
        rm_calls = []
        orig_inner = tools._invoke_inner

        def rm_args(idx):
            return {
                'arm': 'left', 'x_range_m': [-0.2, -0.1], 'y_range_m': [0.0, 0.1],
                'fingertip_z_m': round(0.8 + idx * 0.001, 4), 'step_m': 0.05,
            }

        def tracked_inner(name, args, _orig=orig_inner, _rm=rm_calls):
            if name == 'reach_map':
                _rm.append(args)
                return {'queried_z': args['fingertip_z_m'], 'admitted': True}
            return _orig(name, args)

        monkeypatch.setattr(tools, '_invoke_inner', tracked_inner)
        r_first = tools.invoke('reach_map', rm_args(1))
        r_cached = tools.invoke('reach_map', rm_args(1))
        assert not r_first.get('cached') and r_cached.get('cached') is True
        assert len(rm_calls) == 1
        for idx in range(2, composite_tools.REACH_PER_STATE_FAST + 1):
            assert not tools.invoke('reach_map', rm_args(idx)).get('refused')
        r_capped = tools.invoke('reach_map', rm_args(99))
        assert r_capped.get('refused') is True
        tools.invoke('wait_ticks', {'ticks': 1})
        assert not tools.invoke('reach_map', rm_args(99)).get('refused')

        # (c) recover_pose self-collision detour + multi-window continuation + recover_cost.
        goal_calls = []
        session.backend._ee['left']['arm_joint_qpos'] = [0.5, 0.0, 0.0, 0.0, 0.0, 1.2]
        session.backend.home = lambda arm: {
            'joints': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'pose': [-0.2, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
        }
        session.backend.budget = lambda: types.SimpleNamespace(ticks_left=100)
        session.backend.motion.set_goal_joints = lambda arm, g: goal_calls.append(('set', arm, list(g)))
        session.backend.motion.clear_goal_joints = lambda arm: goal_calls.append(('clear', arm))
        session.backend.kinematics = lambda: types.SimpleNamespace(
            base_origin=lambda arm: [0.0, 0.0, 0.76],
            measured_joints=lambda arm: [0.5, 0.0, 0.0, 0.0, 0.0, 1.2],
            path_screen=lambda arm: (
                lambda q0, q1: {'status': 'blocked', 'limiting_pair': 'link3-link5', 'min_clearance_m': -0.002},
                None,
            ),
        )
        rec_windows = {'n': 0}

        def recover_inner(name, args, _orig=orig_inner, _rw=rec_windows):
            if name == 'recover_pose':
                _rw['n'] += 1
                code = 'native_action_budget_exhausted' if _rw['n'] < 3 else None
                status_str = 'not_reached' if code else 'reached'
                return {'action_result': {
                    'action_id': f'rec-{_rw["n"]}', 'state': 'completed', 'executed_physics_steps': 5,
                    'result': {'execution_status': status_str, 'failure_code': code},
                }}
            return _orig(name, args)

        monkeypatch.setattr(tools, '_invoke_inner', recover_inner)
        rec_out = tools.invoke('recover_pose', {'targets': {'left': 'home'}})
        assert rec_out['recover_windows'] == 3
        assert 'left' in rec_out['wrist_detour_before_recover']
        assert rec_out['recover_cost']['ticks_left_before'] == 100
        assert ('set', 'left', [0.0] * 6) in goal_calls and ('clear', 'left') in goal_calls

        # (d) & (e) move_to / move_pose interrupt_round + round_rules.skip_reason + short-step degrade fallback.
        def line_partial_inner(name, args, _orig=orig_inner):
            if name == 'move_to':
                return {'action_result': {
                    'action_id': 'mv-1', 'state': 'completed', 'executed_physics_steps': 4,
                    'result': {
                        'execution_status': 'not_reached',
                        'failure_code': 'line_partial:self_collision_path',
                        'arms': {'left': {'pose_error': {'translation_m': 0.025, 'orientation_rad': 0.01}}},
                        'line_motion': {'executed': {'stream_fraction': 0.5}},
                    },
                }}
            return _orig(name, args)

        monkeypatch.setattr(tools, '_invoke_inner', line_partial_inner)
        guard_obj.interrupt_round = None
        tools.invoke('move_to', {'targets': {'left': {'position_m': [-0.15, 0.0, 1.0]}}})
        assert guard_obj.interrupt_round and guard_obj.interrupt_round.startswith('move_to stopped part-way')
        assert round_rules.skip_reason('move_pose', guard_obj.interrupt_round, False) is not None
        assert round_rules.skip_reason('finish_episode', guard_obj.interrupt_round, False) is not None
        assert round_rules.skip_reason('observe', guard_obj.interrupt_round, False) is None

        # Short-step degrade fallback on pure world translation <= 0.12 m when planning fails before moving.
        degrade_attempts = []

        def degrade_inner(name, args, _orig=orig_inner, _da=degrade_attempts):
            if name == 'move_to':
                _da.append(args['targets']['left']['position_m'])
                if len(_da) == 1:
                    return {'action_result': {
                        'action_id': 'mv-d1', 'state': 'completed', 'executed_physics_steps': 0,
                        'result': {'execution_status': 'planner_failed', 'failure_code': 'ik_failed'},
                    }}
                return {'action_result': {
                    'action_id': 'mv-d2', 'state': 'completed', 'executed_physics_steps': 5,
                    'result': {'execution_status': 'reached'},
                }}
            return _orig(name, args)

        monkeypatch.setattr(tools, '_invoke_inner', degrade_inner)
        guard_obj.interrupt_round = None
        deg_out = tools.invoke('move_to', {'targets': {'left': {'position_m': [-0.12, 0.0, 1.0]}}})
        assert deg_out['auto_degraded']['applied_fraction'] == 0.66
        assert guard_obj.interrupt_round == 'move_to was shortened to 66% of the requested displacement'

        # (f) end_turn inside run_program (_lazy_publish_depth == 1) flushes lazy publish before reading observation_id.
        monkeypatch.setattr(tools, '_invoke_inner', orig_inner)
        pub_before = len(publish_calls)
        obs_before = pub.current['observation_id']
        prog_out = tools.invoke('run_program', {
            'purpose': 'verify end_turn flushes lazy publish inside program and clears interrupt_round',
            'source': "r = call('end_turn', {'max_ticks': 60})\nresult = {'et_obs': r['observation_id']}",
        })
        assert prog_out['termination'] == 'completed', prog_out
        assert len(publish_calls) == pub_before + 1
        assert prog_out['result']['et_obs'] != obs_before
        assert prog_out['result']['et_obs'] == pub.current['observation_id']
        assert guard_obj.interrupt_round is None

        results[mode] = {
            'recover_windows': rec_out['recover_windows'],
            'detour_pair': rec_out['wrist_detour_before_recover']['left']['limiting_pair'],
            'degraded_fraction': deg_out['auto_degraded']['applied_fraction'],
        }

    assert results['atomic'] == results['legacy_composite']

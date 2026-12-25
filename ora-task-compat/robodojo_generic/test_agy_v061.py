"""Offline tests for ZRH v0.6.1 `agy` CLI (`gemini-4-carbon`, `gemini-4-neon`) integration."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
AGY_RUNTIME = HERE.parents[1] / 'ora-agy-cli' / 'runtime'
for p in (HERE, AGY_RUNTIME):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_launch_formal_accepts_both_gemini_models_and_rejects_fast_speed() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(HERE / 'launch_formal.py'), '--help'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'gemini-4-carbon' in help_proc.stdout
    assert 'gemini-4-neon' in help_proc.stdout

    # Rejects --speed fast for Gemini before storage checks are needed? Storage check runs first in main(),
    # so verify the source guard directly in addition to CLI help.
    launch_src = (HERE / 'launch_formal.py').read_text(encoding='utf-8')
    assert "args.model.startswith(('deepseek','gemini-')) and args.speed!='standard'" in launch_src
    assert "config['policy_model_provider']='agy' if args.model.startswith('gemini-')" in launch_src


def test_formal_cli_dispatches_agy_and_switches_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import formal_cli
    import isaac_storage
    import native_agy
    import providers

    seen_jobs: list[dict] = []

    class FakeAgySession:
        def __init__(self, audit_root, *, run_root=None, read_trace=None):
            self.audit_root = audit_root
            self.run_root = run_root

        def run(self, job):
            seen_jobs.append(job)
            assert getattr(native_agy, '_generic_rss_guard', False) is True
            out = {'report': {'observation': 'ok'}, 'tool_calls': []}
            msg = {'role': 'assistant', 'content': json.dumps(out)}
            return providers.ModelResult('agy', job['model'], out, json.dumps(out), b'{}', msg)

    monkeypatch.setattr(native_agy, 'NativeAgySession', FakeAgySession)
    monkeypatch.setattr(isaac_storage, 'ipc_directory', lambda name: str(tmp_path / 'ipc'))
    (tmp_path / 'ipc').mkdir(parents=True)

    run = tmp_path / 'run'
    public = run / 'public'
    for sub in ('work', 'memory', 'history', 'observations', 'robot', 'task', 'calibration'):
        (public / sub).mkdir(parents=True)

    for model in ('gemini-4-carbon', 'gemini-4-neon'):
        (run / 'request.json').write_text(json.dumps({'model': model, 'speed': 'fast'}), encoding='utf-8')
        res = formal_cli.call(run, public, f'test prompt for {model}', system='sys', round_index=0)
        assert res['output'] == {'report': {'observation': 'ok'}, 'tool_calls': []}

    assert [j['model'] for j in seen_jobs] == ['gemini-4-carbon', 'gemini-4-neon']
    assert all('service_tier' not in j for j in seen_jobs)


def test_qualify_formal_counts_agy_run_command_events() -> None:
    src = (HERE / 'qualify_formal.py').read_text(encoding='utf-8')
    assert "su.get('tool_name')=='run_command'" in src
    assert "Command exited with code 0" in src

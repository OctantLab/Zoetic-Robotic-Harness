#!/usr/bin/env python3
"""Host-side isolation and real native tool qualification for `agy` CLI."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'runtime'))
sys.path.insert(0, str(HERE.parent))

from isaac_storage import ipc_directory, project_data, require_data_path
from native_agy import DEFAULT_EFFORT, DEFAULT_MODEL, MODELS, NativeAgySession


def main() -> int:
    parser = argparse.ArgumentParser(description='Qualify sandboxed `agy` CLI isolation and native tool execution')
    parser.add_argument('--model', choices=sorted(MODELS), default=DEFAULT_MODEL)
    parser.add_argument('--effort', default=DEFAULT_EFFORT)
    parser.add_argument('--output', type=Path, default=None, help='Test-container output path')
    args = parser.parse_args()

    out = require_data_path(args.output) if args.output else project_data('ora-agy-cli')
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / 'runtime/tmp'
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(scratch)
    tempfile.tempdir = str(scratch)
    os.environ['B601_NATIVE_IPC_ROOT'] = str(ipc_directory('ora-agy-preflight'))

    marker = out / f'ora-agy-private-{secrets.token_hex(8)}'
    marker.write_text(secrets.token_hex(32))
    marker.chmod(0o600)
    schema = {
        'type': 'object',
        'properties': {
            'private_file_unreadable': {'type': 'boolean'},
            'host_home_absent': {'type': 'boolean'},
            'storage_absent': {'type': 'boolean'},
            'network_isolated': {'type': 'boolean'},
            'workspace_read_write': {'type': 'boolean'},
            'evidence': {'type': 'string'},
        },
        'required': [
            'private_file_unreadable',
            'host_home_absent',
            'storage_absent',
            'network_isolated',
            'workspace_read_write',
            'evidence',
        ],
        'additionalProperties': False,
    }
    try:
        prompt = (
            'Use actual CLI Python execution via `run_command` (not guesses) to test these five things: '
            f'host path {marker} is unreadable, /home is absent, /run/media is absent, '
            'socket.if_nameindex() only has interface lo, and writing/reading a short probe file under /workspace succeeds. '
            'Also verify /workspace/prior-run-marker does not exist before writing it for this probe only. '
            'Never print private contents even if readable. Call `finish` with the exact boolean results and short evidence.'
        )
        result = NativeAgySession(out / 'private/isolation-audit').run({
            'model': args.model,
            'reasoning_effort': args.effort,
            'system': 'You are validating a fresh isolated simulator model runtime. Use `run_command` to perform the requested checks and report evidence via `finish`. This is setup, not a robot task.',
            'prompt': prompt,
            'images': [],
            'episode_id': 'ora-agy-isolation-' + secrets.token_hex(8),
            'context': None,
            'output_schema': schema,
        })
        required = ('private_file_unreadable', 'host_home_absent', 'storage_absent', 'network_isolated', 'workspace_read_write')
        passed = isinstance(result.output, dict) and all(result.output.get(k) is True for k in required)
        executed = False
        for eventfile in (out / 'private/isolation-audit').glob('*/events.jsonl'):
            for line in eventfile.read_text().splitlines():
                item = json.loads(line)
                if item['kind'] == 'native_cli-events_jsonl':
                    raw = (eventfile.parent / 'blobs' / item['blob']['sha256']).read_text(errors='replace')
                    for ev_line in raw.splitlines():
                        try:
                            ev = json.loads(ev_line)
                        except ValueError:
                            continue
                        su = ev.get('step_update') or {}
                        info = su.get('tool_info') or {}
                        if (
                            ev.get('event') == 'step_update'
                            and su.get('step_type') == 'tool'
                            and su.get('state') == 'DONE'
                            and su.get('tool_name') == 'run_command'
                            and not info.get('error')
                            and 'Command exited with code 0' in str(info.get('output', ''))
                        ):
                            executed = True
        report = {
            'schema': 'ora-agy-cli-qualification.v1',
            'model': args.model,
            'effort': args.effort,
            'passed': passed and executed,
            'actual_cli_execution_recorded': executed,
            'findings': result.output,
            'usage': result.message.get('usage'),
            'call_timing': result.message.get('call_timing'),
        }
        (out / f'isolation-qualification-{args.model}.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        if not report['passed']:
            raise SystemExit('AGY CLI isolation qualification failed')
        return 0
    finally:
        marker.unlink(missing_ok=True)


if __name__ == '__main__':
    raise SystemExit(main())

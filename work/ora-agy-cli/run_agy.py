#!/usr/bin/env python3
"""Standalone operator CLI for audited, sandboxed Antigravity CLI (`agy`).

Allows switching cleanly between `gemini-4-carbon` and `gemini-4-neon` while
keeping the host Gemini API credential isolated behind the Unix socket gateway.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'runtime'
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from native_agy import (
    AGY_BINARY,
    DEFAULT_EFFORT,
    DEFAULT_MAX_REQUESTS,
    DEFAULT_MODEL,
    EFFORTS,
    GEMINI_KEY_FILE,
    MODELS,
    NativeAgySession,
    NativeError,
    load_gemini_key,
)


def _mime_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == '.png':
        return 'image/png'
    if ext == '.webp':
        return 'image/webp'
    if ext in {'.jpg', '.jpeg'}:
        return 'image/jpeg'
    raise ValueError(f'Unsupported image suffix for {path}; expected .png, .jpg, .jpeg, or .webp')


def _default_ipc_root() -> Path:
    if env := os.environ.get('B601_NATIVE_IPC_ROOT'):
        p = Path(env)
    elif (runtime_dir := Path(f'/run/user/{os.getuid()}')).is_dir():
        p = runtime_dir / 'zoetic-agy-ipc'
    else:
        p = Path(tempfile.gettempdir()) / f'zoetic-agy-ipc-{os.getuid()}'
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    return p


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Audited, sandboxed Antigravity CLI (`agy`) runner')
    p.add_argument('--model', choices=sorted(MODELS), default=DEFAULT_MODEL, help='Gemini model to invoke (switch between gemini-4-carbon and gemini-4-neon)')
    p.add_argument('--effort', choices=sorted(EFFORTS), default=DEFAULT_EFFORT, help='Reasoning effort level')
    p.add_argument('--prompt', default=None, help='Prompt string, or "-" to read from stdin')
    p.add_argument('--system', default='You are running inside an isolated workspace. Use your tools carefully and answer accurately.', help='System instructions')
    p.add_argument('--image', action='append', default=[], type=Path, help='Attach an approved PNG/JPEG/WebP image (repeatable)')
    p.add_argument('--schema', type=Path, default=None, help='Optional JSON schema file for structured output via `finish`')
    p.add_argument('--run-root', type=Path, default=None, help='Optional public run root to mount read-only (/observations, /robot, /task, /work, /memory)')
    p.add_argument('--audit-dir', type=Path, default=None, help='Directory to store gateway audit logs and blobs')
    p.add_argument('--conversation-home', type=Path, default=None, help='Optional private-cli-home directory for single-run memory')
    p.add_argument('--conversation-id', default=None, help='Optional conversation ID to resume (requires --conversation-home)')
    p.add_argument('--max-requests', type=int, default=DEFAULT_MAX_REQUESTS, help='Max upstream model requests per call')
    p.add_argument('--dry-run', action='store_true', help='Validate configuration, binary, and host credential availability without calling upstream')
    return p


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    if args.conversation_id and not args.conversation_home:
        raise SystemExit('--conversation-id requires --conversation-home')

    if args.dry_run:
        key_ok = False
        key_source = None
        try:
            load_gemini_key()
            key_ok = True
            if os.environ.get('ZOETIC_GEMINI_KEY_FILE'):
                key_source = 'ZOETIC_GEMINI_KEY_FILE'
            elif GEMINI_KEY_FILE.exists():
                key_source = str(GEMINI_KEY_FILE)
            elif os.environ.get('GEMINI_API_KEY'):
                key_source = 'GEMINI_API_KEY'
        except NativeError:
            key_ok = False
        print(json.dumps({
            'dry_run': True,
            'provider': 'agy',
            'model': args.model,
            'available_models': sorted(MODELS),
            'effort': args.effort,
            'agy_binary': str(AGY_BINARY),
            'agy_binary_exists': AGY_BINARY.is_file(),
            'gemini_key_available': key_ok,
            'gemini_key_source': key_source,
            'run_root': str(args.run_root) if args.run_root else None,
        }, indent=2, ensure_ascii=False))
        return 0

    if args.prompt is None:
        raise SystemExit('--prompt is required unless --dry-run is passed')
    prompt_text = sys.stdin.read() if args.prompt == '-' else args.prompt
    if not prompt_text.strip():
        raise SystemExit('Prompt must be non-empty')

    images = []
    for img_path in args.image:
        images.append({
            'mime_type': _mime_for(img_path),
            'data_b64': base64.b64encode(img_path.read_bytes()).decode('ascii'),
            'label': img_path.name,
        })

    job = {
        'model': args.model,
        'reasoning_effort': args.effort,
        'system': args.system,
        'prompt': prompt_text,
        'images': images,
        'episode_id': f'agy-cli-{uuid.uuid4().hex[:12]}',
        'context': None,
        'max_requests': args.max_requests,
    }
    if args.schema is not None:
        job['output_schema'] = json.loads(args.schema.read_text(encoding='utf-8'))
    if args.conversation_home is not None:
        job['conversation'] = {
            'home': str(args.conversation_home.resolve()),
            'thread_id': args.conversation_id,
        }

    os.environ.setdefault('B601_NATIVE_IPC_ROOT', str(_default_ipc_root()))
    temp_ctx = None
    if args.audit_dir is not None:
        audit_dir = args.audit_dir.resolve()
        audit_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix='ora-agy-audit-')
        audit_dir = Path(temp_ctx.name) / 'private-cli-audit'
        audit_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = NativeAgySession(
            audit_dir,
            run_root=str(args.run_root.resolve()) if args.run_root else None,
        ).run(job)
        print(json.dumps({
            'provider': result.provider,
            'model': result.model,
            'effort': args.effort,
            'conversation_id': result.message.get('conversation_id'),
            'output': result.output,
            'text': result.text,
            'usage': result.message.get('usage'),
            'call_timing': result.message.get('call_timing'),
            'audit_dir': str(audit_dir),
        }, indent=2, ensure_ascii=False))
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == '__main__':
    raise SystemExit(main())

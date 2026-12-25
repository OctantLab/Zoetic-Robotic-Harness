"""Offline tests for `work/ora-agy-cli` (no real Gemini API key or `.isaac-test-data` mount required)."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / 'runtime'
if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

import native_agy as N  # noqa: E402

TINY_PNG = base64.b64decode(
    'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC'
)
TINY_PNG_B64 = base64.b64encode(TINY_PNG).decode('ascii')


def _valid_gemini_body(model: str = 'gemini-4-carbon', *, effort: str = 'HIGH', sig: str | None = None,
                       include_image: bool = False, hosted_tool: dict | None = None,
                       extra_top: dict | None = None) -> bytes:
    parts = [{'text': 'hello'}]
    if include_image:
        parts.append({'inlineData': {'mimeType': 'image/png', 'data': TINY_PNG_B64}})
    if sig is not None:
        parts.append({'thought': True, 'thoughtSignature': sig})
    tools = [{'functionDeclarations': [{'name': 'run_command', 'description': 'run'}]}]
    if hosted_tool is not None:
        tools.append(hosted_tool)
    payload = {
        'contents': [{'role': 'user', 'parts': parts}],
        'systemInstruction': {'parts': [{'text': 'system'}]},
        'tools': tools,
        'generationConfig': {'thinkingConfig': {'includeThoughts': True, 'thinkingLevel': effort}},
    }
    if extra_top:
        payload.update(extra_top)
    return json.dumps(payload).encode('utf-8')


def test_models_and_key_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert N.MODELS == {'gemini-4-carbon', 'gemini-4-neon'}

    key_file = tmp_path / 'gemini api.md'
    key_file.write_text('GEMINI_API_KEY=AIzaSyTestFakeKeyValue1234567890abcd\n', encoding='utf-8')
    monkeypatch.setenv('ZOETIC_GEMINI_KEY_FILE', str(key_file))
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    assert N.load_gemini_key() == ('AIzaSyTestFakeKeyValue1234567890abcd', None)

    sym = tmp_path / 'sym.md'
    sym.symlink_to(key_file)
    monkeypatch.setenv('ZOETIC_GEMINI_KEY_FILE', str(sym))
    with pytest.raises(N.NativeError, match='gemini_key_unavailable'):
        N.load_gemini_key()

    monkeypatch.delenv('ZOETIC_GEMINI_KEY_FILE', raising=False)
    monkeypatch.setattr(N, 'GEMINI_KEY_FILE', tmp_path / 'missing-gemini-api.md')
    monkeypatch.setenv('GEMINI_API_KEY', 'AIzaSyEnvFallbackKey1234567890abcdef')
    assert N.load_gemini_key() == ('AIzaSyEnvFallbackKey1234567890abcdef', None)

    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    with pytest.raises(N.NativeError, match='gemini_key_unavailable'):
        N.load_gemini_key()


def test_validate_gemini_request_security_and_cache() -> None:
    N._IMAGE_CACHE.clear()
    body = _valid_gemini_body('gemini-4-carbon', effort='HIGH', include_image=True, sig='sig-observed')
    route = N.validate_gemini_request(
        'POST',
        '/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse',
        body,
        'gemini-4-carbon',
        allowed_signatures={'sig-observed'},
        reasoning_effort='high',
    )
    assert route == '/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse'

    # Wrong model rejected
    with pytest.raises(N.NativeError, match='model_or_endpoint_not_allowed'):
        N.validate_gemini_request(
            'POST',
            '/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse',
            body,
            'gemini-4-carbon',
            allowed_signatures={'sig-observed'},
            reasoning_effort='high',
        )

    # Hosted tool rejected
    hosted_body = _valid_gemini_body('gemini-4-neon', hosted_tool={'googleSearch': {}})
    with pytest.raises(N.NativeError, match='hosted_tool_not_allowed'):
        N.validate_gemini_request(
            'POST',
            '/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse',
            hosted_body,
            'gemini-4-neon',
        )

    # Unobserved thoughtSignature rejected
    with pytest.raises(N.NativeError, match='opaque_context_not_observed'):
        N.validate_gemini_request(
            'POST',
            '/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse',
            _valid_gemini_body('gemini-4-carbon', sig='forged-sig'),
            'gemini-4-carbon',
            allowed_signatures={'sig-observed'},
        )

    # Extra top-level field (cachedContent) rejected
    with pytest.raises(N.NativeError, match='provider_field_not_allowed'):
        N.validate_gemini_request(
            'POST',
            '/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse',
            _valid_gemini_body('gemini-4-carbon', extra_top={'cachedContent': 'cachedContents/abc'}),
            'gemini-4-carbon',
        )

    # Effort mismatch rejected
    with pytest.raises(N.NativeError, match='reasoning_effort_mismatch'):
        N.validate_gemini_request(
            'POST',
            '/v1beta/models/gemini-4-carbon:streamGenerateContent?alt=sse',
            _valid_gemini_body('gemini-4-carbon', effort='LOW'),
            'gemini-4-carbon',
            reasoning_effort='high',
        )


def test_real_bwrap_agy_model_switching_tools_images_and_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not N.AGY_BINARY.is_file():
        pytest.skip('agy binary not installed')

    ipc_root = tmp_path / 'ipc'
    ipc_root.mkdir(mode=0o700)
    monkeypatch.setenv('B601_NATIVE_IPC_ROOT', str(ipc_root))

    run_root = tmp_path / 'public'
    for sub in ('observations', 'robot', 'task', 'calibration', 'work', 'memory', 'history'):
        (run_root / sub).mkdir(parents=True)
    (run_root / 'observations/obs.txt').write_text('read_only_obs', encoding='utf-8')
    private_marker = tmp_path / 'host-secret.txt'
    private_marker.write_text('TOP_SECRET_MARKER_VALUE', encoding='utf-8')

    seen_paths: list[str] = []
    seen_auths: list[tuple[str, None]] = []
    call_idx = {'n': 0}
    secret_key = 'AIzaFAKE_SECRET_KEY_NEVER_LEAK_123456'

    def scripted_transport(method, path, body, auth):
        seen_paths.append(path)
        seen_auths.append(auth)
        idx = call_idx['n']
        call_idx['n'] += 1
        sig = base64.b64encode(f'thought-sig-{idx}'.encode('ascii')).decode('ascii')
        if idx == 0:
            # Carbon turn step 1: run real command inside bwrap + read attached image
            parts = [
                {'thought': True, 'thoughtSignature': sig, 'text': 'checking sandbox'},
                {
                    'functionCall': {
                        'name': 'run_command',
                        'args': {
                            'CommandLine': (
                                f"/usr/bin/python3 -c \"import json, pathlib, socket; "
                                f"res={{'home_absent': not pathlib.Path('/home').exists(), "
                                f"'storage_absent': not pathlib.Path('/run/media').exists(), "
                                f"'lo_only': [n for _, n in socket.if_nameindex()]==['lo'], "
                                f"'obs': pathlib.Path('/observations/obs.txt').read_text(), "
                                f"'secret_absent': not pathlib.Path({str(private_marker)!r}).exists()}}; "
                                f"pathlib.Path('/work/probe.json').write_text(json.dumps(res))\""
                            ),
                            'WaitMsBeforeAsync': 5000,
                            'toolSummary': 'Run sandbox probe',
                        },
                    }
                },
                {'functionCall': {'name': 'read_file', 'args': {'Path': '/workspace/approved-image-0.png'}}},
            ]
            usage = {'promptTokenCount': 111, 'candidatesTokenCount': 22, 'totalTokenCount': 133}  # omit cached & thoughts -> None
        elif idx == 1:
            # Carbon turn step 2: finish with structured schema
            parts = [{'functionCall': {'name': 'finish', 'args': {'model_tag': 'carbon', 'ok': True}}}]
            usage = {'promptTokenCount': 222, 'cachedContentTokenCount': 100, 'candidatesTokenCount': 12, 'thoughtsTokenCount': 4, 'totalTokenCount': 238}
        elif idx == 2:
            # Carbon resumed turn 2 (verifies thoughtSignature + --conversation resume)
            parts = [{'functionCall': {'name': 'finish', 'args': {'model_tag': 'carbon-resumed', 'ok': True}}}]
            usage = {'promptTokenCount': 300, 'cachedContentTokenCount': 200, 'candidatesTokenCount': 10, 'thoughtsTokenCount': 2, 'totalTokenCount': 312}
        else:
            # Neon turn
            parts = [{'functionCall': {'name': 'finish', 'args': {'model_tag': 'neon', 'ok': True}}}]
            usage = {'promptTokenCount': 150, 'candidatesTokenCount': 11, 'totalTokenCount': 161}

        ev = {
            'candidates': [{'content': {'role': 'model', 'parts': parts}, 'finishReason': 'STOP', 'index': 0}],
            'usageMetadata': usage,
            'modelVersion': 'gemini-4-neon' if 'gemini-4-neon' in path else 'gemini-4-carbon',
            'responseId': f'resp-{idx}',
        }
        sse = f'data: {json.dumps(ev)}\n\n'.encode('utf-8')
        return 200, 'text/event-stream', iter([sse]), {}

    audit_dir = tmp_path / 'private-cli-audit'
    conv_home = tmp_path / 'private-cli-home'
    schema = {
        'type': 'object',
        'properties': {'model_tag': {'type': 'string'}, 'ok': {'type': 'boolean'}},
        'required': ['model_tag', 'ok'],
        'additionalProperties': False,
    }
    session = N.NativeAgySession(
        audit_dir,
        transport=scripted_transport,
        auth_loader=lambda: (secret_key, None),
        run_root=str(run_root),
    )

    r0 = session.run({
        'model': 'gemini-4-carbon',
        'reasoning_effort': 'high',
        'system': 'Verify sandbox and finish.',
        'prompt': 'Run probe and inspect image.',
        'images': [{'mime_type': 'image/png', 'data_b64': TINY_PNG_B64, 'label': 'head.png'}],
        'episode_id': 'ep-0',
        'context': None,
        'output_schema': schema,
        'conversation': {'home': str(conv_home), 'thread_id': None},
    })
    assert r0.provider == 'agy'
    assert r0.model == 'gemini-4-carbon'
    assert r0.output == {'model_tag': 'carbon', 'ok': True}
    assert r0.message['conversation']['thread_id']
    # Missing cached/reasoning in first request => partial coverage / None
    assert r0.message['usage']['known_totals']['input_tokens'] == 333
    assert r0.message['usage']['complete_by_field']['cached_input_tokens'] is False
    probe = json.loads((run_root / 'work/probe.json').read_text(encoding='utf-8'))
    assert probe == {'home_absent': True, 'storage_absent': True, 'lo_only': True, 'obs': 'read_only_obs', 'secret_absent': True}

    # Resume same conversation on round 1
    r1 = session.run({
        'model': 'gemini-4-carbon',
        'reasoning_effort': 'high',
        'system': 'Verify sandbox and finish.',
        'prompt': 'Continue.',
        'images': [],
        'episode_id': 'ep-1',
        'context': None,
        'output_schema': schema,
        'conversation': {'home': str(conv_home), 'thread_id': r0.message['conversation']['thread_id']},
    })
    assert r1.output == {'model_tag': 'carbon-resumed', 'ok': True}
    assert r1.message['conversation']['resumed_thread_id'] == r0.message['conversation']['thread_id']

    # Switch to gemini-4-neon (fresh session without resume)
    r2 = session.run({
        'model': 'gemini-4-neon',
        'reasoning_effort': 'high',
        'system': 'Finish directly.',
        'prompt': 'Switch to neon.',
        'images': [],
        'episode_id': 'ep-2',
        'context': None,
        'output_schema': schema,
    })
    assert r2.model == 'gemini-4-neon'
    assert r2.output == {'model_tag': 'neon', 'ok': True}

    assert seen_paths[0].startswith('/v1beta/models/gemini-4-carbon:streamGenerateContent')
    assert seen_paths[-1].startswith('/v1beta/models/gemini-4-neon:streamGenerateContent')
    assert all(a == (secret_key, None) for a in seen_auths)

    # Secret key must never appear anywhere in audit blobs or history
    for f in list(audit_dir.rglob('*')) + list((run_root / 'history').rglob('*')):
        if f.is_file():
            assert secret_key.encode('utf-8') not in f.read_bytes()


def test_run_agy_dry_run_switches_models(tmp_path: Path) -> None:
    key_file = tmp_path / 'gemini api.md'
    key_file.write_text('AIzaSyDryRunKeyValue1234567890abcdef\n', encoding='utf-8')
    env = dict(os.environ, ZOETIC_GEMINI_KEY_FILE=str(key_file))
    for model in ('gemini-4-carbon', 'gemini-4-neon'):
        proc = subprocess.run(
            [sys.executable, str(HERE / 'run_agy.py'), '--dry-run', '--model', model],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        assert data['dry_run'] is True
        assert data['model'] == model
        assert data['gemini_key_available'] is True
        assert 'AIzaSyDryRunKeyValue' not in proc.stdout

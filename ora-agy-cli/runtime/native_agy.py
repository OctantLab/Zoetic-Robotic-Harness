"""Audited native Antigravity CLI (`agy`) behind a credential-free external namespace.

Host factory -> per-session Unix HTTP gateway -> network-isolated CLI. Only the
host gateway reads the normal Gemini API credential; real credentials never enter
`agy`'s environment, files, command line, or audit. No host fallback exists.
Supports switching between `gemini-4-carbon` and `gemini-4-neon`.
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import queue
import re
import resource
import secrets
import signal
import socket
import socketserver
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

_RESOLVED_SELF = Path(__file__).resolve()
_CODEX_RUNTIME = (
    _RESOLVED_SELF.parents[2] / 'ora-codex-cli' / 'runtime'
    if len(_RESOLVED_SELF.parents) > 2
    else Path('/')
)
if _CODEX_RUNTIME != Path('/') and _CODEX_RUNTIME.is_dir() and str(_CODEX_RUNTIME) not in sys.path:
    sys.path.insert(0, str(_CODEX_RUNTIME))

from providers import ModelResult, ProviderError, canonical, parse_output

MODELS = {'gemini-4-carbon', 'gemini-4-neon'}
DEFAULT_MODEL = 'gemini-4-carbon'
EFFORTS = {'low', 'medium', 'high', 'xhigh', 'max'}
DEFAULT_EFFORT = 'high'
_EFFORT_TO_THINKING_LEVELS = {
    'low': {'LOW'},
    'medium': {'MEDIUM'},
    'high': {'HIGH'},
    'xhigh': {'XHIGH', 'HIGH'},
    'max': {'MAX', 'HIGH'},
}
MAX_INPUT = 64 * 1024 * 1024
MAX_OUTPUT = 16 * 1024 * 1024
MAX_CONVERSATION_FILE = 512 * 1024 * 1024
DEFAULT_MAX_REQUESTS = 24
SKIP_THOUGHT_SIGNATURE = 'c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I='  # base64("skip_thought_signature_validator")

AGY_BINARY = (Path.home() / '.local/bin/agy')
GEMINI_HOST = 'generativelanguage.googleapis.com'
GEMINI_KEY_FILE = (Path.home() / '.config/zrh/gemini.md')
DENIED_AGY_TOOLS = (
    'search_web',
    'read_url_content',
    'open_browser_url',
    'browser_subagent',
    'search_marketplace',
)
NATIVE_LOGS = ('cli-events.jsonl', 'cli-stderr.txt', 'runtime.trace', 'helper-stderr.txt')


class NativeError(ProviderError):
    pass


def file_size_limit(job):
    """Largest file the CLI may write: 16 MiB, or 512 MiB with single-run memory."""
    return MAX_CONVERSATION_FILE if job.get('conversation') else MAX_OUTPUT


def token_usage_summary(requests):
    """Provider-reported counts only. Cached/reasoning counts are subsets."""
    requests = list(requests)
    fields = ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_tokens', 'total_tokens')
    totals, coverage = {}, {}
    for field in fields:
        known = [r[field] for r in requests if type(r.get(field)) is int and r[field] >= 0]
        totals[field] = sum(known) if known else None
        coverage[field] = len(known) == len(requests)
    return {
        'source': 'provider response usageMetadata; no character-based estimates',
        'requests_attempted': len(requests),
        'known_totals': totals,
        'complete_by_field': coverage,
        'requests': requests,
        'note': 'cached_input_tokens is included in input_tokens; reasoning_tokens is included in output_tokens. Missing usage is unknown, not zero.',
    }


def save_usage(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + secrets.token_hex(4) + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(canonical(value) + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def read_regular_file(path: Path, limit: int) -> bytes:
    """Never let an untrusted child cause a host read through a symlink/FIFO."""
    descriptor = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > limit:
            raise NativeError('untrusted_output_not_regular_or_too_large')
        chunks, count = [], 0
        while True:
            chunk = os.read(descriptor, min(65536, limit + 1 - count))
            if not chunk:
                return b''.join(chunks)
            chunks.append(chunk)
            count += len(chunk)
            if count > limit:
                raise NativeError('native_output_too_large')
    except OSError:
        raise NativeError('untrusted_output_unreadable') from None
    finally:
        if descriptor is not None:
            os.close(descriptor)


def read_regular_tail(path: Path, limit: int):
    """(last `limit` bytes of a regular file, its size), with symlink/FIFO guard."""
    descriptor = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise NativeError('untrusted_output_not_regular_or_too_large')
        os.lseek(descriptor, max(0, metadata.st_size - limit), os.SEEK_SET)
        chunks, count = [], 0
        while count < limit:
            chunk = os.read(descriptor, min(65536, limit - count))
            if not chunk:
                break
            chunks.append(chunk)
            count += len(chunk)
        return b''.join(chunks), metadata.st_size
    except OSError:
        raise NativeError('untrusted_output_unreadable') from None
    finally:
        if descriptor is not None:
            os.close(descriptor)


def collect_exit(audit, session, code, workspace, bootstrap, history=None, names=NATIVE_LOGS, limit=MAX_OUTPUT):
    """Record how the CLI process ended, then its logs, one file at a time."""
    audit.record('native_process_exit', canonical({'returncode': code}), {'session': session})
    if code != 0:
        try:
            data, size = read_regular_tail(bootstrap, limit)
            if size > limit:
                data = b'[only the last %d of %d bytes kept]\n' % (limit, size) + data
        except NativeError as exc:
            data = ('bootstrap log not readable: ' + str(exc)).encode()
        audit.record('native_bootstrap_error', data, {'session': session})
    skipped = []
    for name in names:
        path = Path(workspace) / name
        if not os.path.lexists(path):
            continue
        try:
            data = read_regular_file(path, limit)
        except NativeError as exc:
            try:
                size = os.lstat(path).st_size
            except OSError:
                size = None
            skipped.append({'name': name, 'size_bytes': size, 'limit_bytes': limit, 'reason': str(exc)})
            continue
        audit.record('native_' + name.replace('.', '_'), data, {'session': session})
        if history is not None:
            (Path(history) / ('native-' + session + '-' + name)).write_bytes(data)
    if skipped:
        audit.record('native_log_not_collected', canonical({'files': skipped}), {'session': session})
    return skipped


def _extract_api_key_token(raw_text: str) -> str | None:
    match = re.search(r'AIza[A-Za-z0-9_-]{20,}', raw_text)
    if match:
        return match.group(0)
    stripped = raw_text.strip()
    if stripped and len(stripped) >= 16 and not any(ch.isspace() or ord(ch) < 32 or ord(ch) >= 127 for ch in stripped):
        return stripped
    return None


def load_gemini_key():
    """Read host Gemini API key from ZOETIC_GEMINI_KEY_FILE, GEMINI_KEY_FILE, or GEMINI_API_KEY.

    Never returned through RPC, logged, or written into any run directory or sandbox.
    """
    candidates = []
    env_file = os.environ.get('ZOETIC_GEMINI_KEY_FILE')
    if env_file:
        candidates.append(Path(env_file))
    elif GEMINI_KEY_FILE.exists():
        candidates.append(GEMINI_KEY_FILE)

    for key_path in candidates:
        try:
            if key_path.is_symlink() or not key_path.is_file() or key_path.stat().st_size > 4096:
                raise ValueError()
            raw = read_regular_file(key_path, 4096).decode('utf-8', 'replace')
            token = _extract_api_key_token(raw)
            if not token:
                raise ValueError()
            return token, None
        except (OSError, ValueError, NativeError):
            raise NativeError('gemini_key_unavailable') from None

    env_key = os.environ.get('GEMINI_API_KEY', '')
    token = _extract_api_key_token(env_key)
    if token:
        return token, None
    raise NativeError('gemini_key_unavailable')


def gemini_transport(method, path, body, auth):
    """Exact validated body to generativelanguage.googleapis.com. No redirects, no proxy env."""
    token, _ = auth
    headers = {
        'x-goog-api-key': token,
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream, application/json',
        'Accept-Encoding': 'identity',
    }
    connection = http.client.HTTPSConnection(GEMINI_HOST, timeout=None, context=ssl.create_default_context())
    try:
        connection.request(method, path, body=body or None, headers=headers)
        response = connection.getresponse()
    except (OSError, http.client.HTTPException):
        connection.close()
        raise NativeError('upstream_transport_failed') from None

    def chunks():
        try:
            while True:
                chunk = response.read1(8192)
                if not chunk:
                    break
                yield chunk
        finally:
            response.close()
            connection.close()

    return response.status, response.getheader('Content-Type', 'application/octet-stream'), chunks(), {}


_IMAGE_CACHE_LOCK = threading.Lock()
_IMAGE_CACHE: OrderedDict[str, int] = OrderedDict()
_IMAGE_CACHE_MAX = 4096


def validate_gemini_request(method, path, body, model, allowed_signatures=(), reasoning_effort=None):
    """Restrict egress to one Gemini model, locally supplied data, and local function tools."""
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or parsed.fragment:
        raise NativeError('invalid_endpoint')
    if method != 'POST':
        raise NativeError('endpoint_not_allowed')
    m = re.fullmatch(rf'/v1beta/models/{re.escape(model)}:(streamGenerateContent|generateContent|countTokens)', parsed.path)
    if not m:
        raise NativeError('model_or_endpoint_not_allowed')
    action = m.group(1)
    if action == 'streamGenerateContent':
        if parsed.query not in {'', 'alt=sse'}:
            raise NativeError('endpoint_not_allowed')
    elif parsed.query:
        raise NativeError('endpoint_not_allowed')

    try:
        value = json.loads(body)
    except (ValueError, UnicodeError):
        raise NativeError('invalid_provider_json') from None
    if not isinstance(value, dict):
        raise NativeError('invalid_provider_json')

    allowed_top = {'contents', 'systemInstruction', 'tools', 'toolConfig', 'generationConfig', 'safetySettings'}
    if set(value) - allowed_top:
        raise NativeError('provider_field_not_allowed')

    for tool in value.get('tools', []):
        if not isinstance(tool, dict) or not set(tool) <= {'functionDeclarations'}:
            raise NativeError('hosted_tool_not_allowed')

    if reasoning_effort and action in {'streamGenerateContent', 'generateContent'}:
        expected = _EFFORT_TO_THINKING_LEVELS.get(reasoning_effort)
        if not expected:
            raise NativeError('reasoning_effort_not_allowed')
        gen_cfg = value.get('generationConfig') or {}
        t_cfg = gen_cfg.get('thinkingConfig') if isinstance(gen_cfg, dict) else None
        lvl = t_cfg.get('thinkingLevel') if isinstance(t_cfg, dict) else None
        if lvl not in expected:
            raise NativeError('reasoning_effort_mismatch')

    def _validate_inline(inline_obj):
        if not isinstance(inline_obj, dict) or not set(inline_obj) <= {'mimeType', 'data'}:
            raise NativeError('invalid_image_data')
        mime = inline_obj.get('mimeType')
        data_b64 = inline_obj.get('data')
        if mime not in {'image/png', 'image/jpeg', 'image/webp'} or not isinstance(data_b64, str):
            raise NativeError('remote_image_not_allowed')
        try:
            raw_ascii = data_b64.encode('ascii')
        except UnicodeEncodeError:
            raise NativeError('invalid_image_data') from None
        digest = hashlib.sha256(mime.encode('ascii') + b':' + raw_ascii).hexdigest()
        with _IMAGE_CACHE_LOCK:
            if digest in _IMAGE_CACHE:
                _IMAGE_CACHE.move_to_end(digest)
                return
        try:
            decoded = base64.b64decode(raw_ascii, validate=True)
        except ValueError:
            raise NativeError('invalid_image_data') from None
        if not decoded or len(decoded) > MAX_OUTPUT:
            raise NativeError('invalid_image_size')
        with _IMAGE_CACHE_LOCK:
            _IMAGE_CACHE[digest] = len(decoded)
            if len(_IMAGE_CACHE) > _IMAGE_CACHE_MAX:
                _IMAGE_CACHE.popitem(last=False)

    def _inspect(node):
        if isinstance(node, list):
            for nested in node:
                _inspect(nested)
        elif isinstance(node, dict):
            for key, nested in node.items():
                if key in {'fileData', 'fileUri', 'executableCode', 'codeExecutionResult'}:
                    raise NativeError('remote_resource_not_allowed')
                if key == 'inlineData':
                    _validate_inline(nested)
                elif key == 'thoughtSignature' and nested is not None:
                    if not isinstance(nested, str) or (nested != SKIP_THOUGHT_SIGNATURE and nested not in allowed_signatures):
                        raise NativeError('opaque_context_not_observed')
                else:
                    _inspect(nested)

    _inspect(value.get('contents', []))
    _inspect(value.get('systemInstruction'))
    return parsed.path + ('?' + parsed.query if parsed.query else '')


class ObservedEncrypted:
    """Opaque provider content (`thoughtSignature`) the CLI may send back."""

    def __init__(self, current, earlier_hashes=()):
        self.current, self.earlier = current, frozenset(earlier_hashes)

    def __contains__(self, value):
        if value in self.current:
            return True
        return bool(self.earlier) and isinstance(value, str) and hashlib.sha256(value.encode()).hexdigest() in self.earlier


def observed_file(audit_root):
    return Path(audit_root).resolve().parent / 'private-cli-observed.json'


def load_observed(audit_root):
    try:
        values = json.loads(observed_file(audit_root).read_text())
        return {v for v in values if isinstance(v, str) and re.fullmatch(r'[0-9a-f]{64}', v)}
    except (OSError, ValueError):
        return set()


def save_observed(audit_root, earlier, current):
    target = observed_file(audit_root)
    temporary = target.with_name('.' + target.name + '.' + secrets.token_hex(4) + '.tmp')
    values = sorted(set(earlier) | {hashlib.sha256(v.encode()).hexdigest() for v in current if isinstance(v, str)})
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(json.dumps(values).encode())
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return len(values)


def validate_conversation(conversation):
    """Optional continuous conversation (single-run memory)."""
    if not isinstance(conversation, dict) or set(conversation) != {'home', 'thread_id'}:
        raise NativeError('invalid_conversation')
    home, thread = conversation['home'], conversation['thread_id']
    if not isinstance(home, str) or not Path(home).is_absolute() or Path(home).is_symlink():
        raise NativeError('invalid_conversation')
    if thread is not None and (not isinstance(thread, str) or not re.fullmatch(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}', thread)):
        raise NativeError('invalid_conversation')


def allowed_conversation_home(audit_root, home):
    expected = Path(audit_root).resolve().parent / 'private-cli-home'
    if os.path.normpath(home) != home or Path(home).resolve() != expected or expected.is_symlink():
        raise NativeError('conversation_home_not_allowed')
    return expected


def conversation_thread(events_path):
    """Conversation id reported by `agy` (`result` or `init` event), or None."""
    try:
        with Path(events_path).open('rb') as stream:
            for line in stream:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get('event') == 'result' and isinstance((ev.get('result') or {}).get('conversation_id'), str):
                    cid = ev['result']['conversation_id']
                    if cid:
                        return cid
                if isinstance(ev.get('conversation_id'), str) and ev['conversation_id']:
                    return ev['conversation_id']
    except OSError:
        pass
    return None


def validate_generate(value):
    required = {'model', 'system', 'prompt', 'images', 'episode_id', 'context'}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - {'reasoning_effort', 'output_schema', 'conversation', 'max_requests'}:
        raise NativeError('invalid_native_request')
    if 'conversation' in value:
        validate_conversation(value['conversation'])
    if 'reasoning_effort' in value and value['reasoning_effort'] not in EFFORTS:
        raise NativeError('reasoning_effort_not_allowed')
    if value['model'] not in MODELS:
        raise NativeError('model_not_allowed')
    for field in ('system', 'prompt', 'episode_id'):
        if not isinstance(value[field], str) or not value[field]:
            raise NativeError('invalid_native_request')
    if len(value['episode_id']) > 200 or not isinstance(value['images'], list) or len(value['images']) > 64:
        raise NativeError('invalid_native_request')
    if value['context'] is not None and not isinstance(value['context'], dict):
        raise NativeError('invalid_native_context')
    for image in value['images']:
        if not isinstance(image, dict) or set(image) != {'mime_type', 'data_b64', 'label'}:
            raise NativeError('invalid_native_image')
        if image['mime_type'] not in {'image/png', 'image/jpeg', 'image/webp'}:
            raise NativeError('invalid_native_image')
        if not isinstance(image['label'], str) or len(image['label']) > 1000:
            raise NativeError('invalid_native_image')
        try:
            data = base64.b64decode(image['data_b64'], validate=True)
        except (ValueError, TypeError):
            raise NativeError('invalid_native_image') from None
        if not data or len(data) > MAX_OUTPUT:
            raise NativeError('invalid_native_image')
    if len(canonical(value)) > MAX_INPUT:
        raise NativeError('native_request_too_large')


def _int_or_none(value):
    return value if type(value) is int and value >= 0 else None


class AuditedGeminiGateway:
    def __init__(self, audit, model, token, *, transport=gemini_transport, auth_loader=load_gemini_key,
                 max_requests=DEFAULT_MAX_REQUESTS, deadline=None, reasoning_effort=None):
        self.audit, self.model, self.token = audit, model, token
        self.transport, self.auth_loader = transport, auth_loader
        self.max_requests, self.count = max_requests, 0
        if deadline is not None:
            raise ValueError('Native LLM calls have no deadline')
        self.lock = threading.Lock()
        self.response_states = {}
        self.observed_encrypted = set()
        self.earlier_observed = frozenset()
        self.reasoning_effort = reasoning_effort
        self.usage_requests = {}

    def usage_summary(self):
        return token_usage_summary(self.usage_requests.values())

    def exchange(self, method, path, api_key_header, body, emit_status, emit_chunk):
        if api_key_header != self.token:
            raise NativeError('gateway_auth_failed')
        if len(body) > MAX_INPUT:
            raise NativeError('provider_request_too_large')
        with self.lock:
            self.count += 1
            number = self.count
        context = {'provider': 'agy', 'model': self.model, 'request_number': number, 'method': method, 'route': path[:300]}
        if number > self.max_requests:
            self.audit.record('native_gateway_denied', canonical({'code': 'session_budget_exhausted', 'max_requests': self.max_requests}), context)
            raise NativeError('session_budget_exhausted')
        self.audit.record('native_gateway_received', body, context)
        try:
            allowed = ObservedEncrypted(self.observed_encrypted, self.earlier_observed) if self.earlier_observed else self.observed_encrypted
            route = validate_gemini_request(method, path, body, self.model, allowed, reasoning_effort=self.reasoning_effort)
        except NativeError as exc:
            self.audit.record('native_gateway_denied', canonical({'code': str(exc)}), context)
            raise
        self.audit.record('egress_intent', body, context)
        is_generate = ':streamGenerateContent' in route or ':generateContent' in route
        is_stream = ':streamGenerateContent' in route
        if is_generate:
            self.response_states[number] = 'pending'
        auth = self.auth_loader()
        if is_generate:
            self.usage_requests[number] = {
                'request_number': number,
                'route': route,
                'model': self.model,
                'reasoning_effort': self.reasoning_effort,
                'status': 'attempted_usage_unknown',
            }
            save_usage(self.audit.root / 'token_usage.json', self.usage_summary())
        result = self.transport(method, route, body, auth)
        status, content_type, chunks = result[:3]
        self.audit.record('native_response_status', canonical({'status': status, 'content_type': content_type}), context)
        emit_status(status, content_type)
        total = 0
        buffer = b''
        completed = False
        failed = False

        def collect_usage(payload):
            if not isinstance(payload, dict):
                return
            record = self.usage_requests.get(number)
            if record is None:
                return
            if isinstance(payload.get('responseId'), str):
                record['response_id'] = payload['responseId']
            cands = payload.get('candidates')
            if isinstance(cands, list) and cands and isinstance(cands[0], dict) and cands[0].get('finishReason'):
                record['status'] = str(cands[0]['finishReason']).lower()
            meta = payload.get('usageMetadata')
            if not isinstance(meta, dict):
                return
            mappings = {
                'input_tokens': _int_or_none(meta.get('promptTokenCount')),
                'cached_input_tokens': _int_or_none(meta.get('cachedContentTokenCount')),
                'output_tokens': _int_or_none(meta.get('candidatesTokenCount')),
                'reasoning_tokens': _int_or_none(meta.get('thoughtsTokenCount')),
                'total_tokens': _int_or_none(meta.get('totalTokenCount')),
            }
            for k, v in mappings.items():
                record[k] = v

        def collect_signatures(item):
            if isinstance(item, dict):
                sig = item.get('thoughtSignature')
                if isinstance(sig, str):
                    self.observed_encrypted.add(sig)
                for val in item.values():
                    collect_signatures(val)
            elif isinstance(item, list):
                for val in item:
                    collect_signatures(val)

        def inspect_event(item):
            nonlocal completed, failed
            collect_signatures(item)
            collect_usage(item)
            if isinstance(item, dict) and 'error' in item:
                failed = True
            cands = item.get('candidates') if isinstance(item, dict) else None
            if isinstance(cands, list):
                for c in cands:
                    if isinstance(c, dict) and c.get('finishReason'):
                        completed = True

        try:
            for index, chunk in enumerate(chunks):
                total += len(chunk)
                self.audit.record('native_response_chunk', chunk, dict(context, chunk=index))
                if total > MAX_OUTPUT:
                    raise NativeError('provider_response_budget_exhausted')
                if is_stream:
                    buffer = (buffer + chunk).replace(b'\r\n', b'\n')
                    while b'\n\n' in buffer:
                        event, buffer = buffer.split(b'\n\n', 1)
                        lines = [line[5:].strip() for line in event.splitlines() if line.startswith(b'data:')]
                        if not lines or lines == [b'[DONE]']:
                            continue
                        try:
                            item = json.loads(b'\n'.join(lines))
                        except ValueError:
                            failed = True
                            continue
                        inspect_event(item)
                elif is_generate:
                    buffer += chunk
                emit_chunk(chunk)
            if is_stream:
                if buffer.strip():
                    lines = [line[5:].strip() for line in buffer.splitlines() if line.startswith(b'data:')]
                    if lines and lines != [b'[DONE]']:
                        try:
                            inspect_event(json.loads(b'\n'.join(lines)))
                        except ValueError:
                            failed = True
                    elif not lines:
                        failed = True
                self.response_states[number] = 'completed' if completed and not failed and 200 <= status < 300 else 'failed'
                self.audit.record('native_stream_terminal', canonical({'state': self.response_states[number]}), context)
                if self.response_states[number] != 'completed':
                    raise NativeError('incomplete_model_stream')
            elif is_generate:
                try:
                    parsed = json.loads(buffer)
                    inspect_event(parsed)
                except ValueError:
                    failed = True
                self.response_states[number] = 'completed' if completed and not failed and 200 <= status < 300 else 'failed'
                self.audit.record('native_generate_terminal', canonical({'state': self.response_states[number]}), context)
                if self.response_states[number] != 'completed':
                    raise NativeError('incomplete_model_response')
        finally:
            if hasattr(chunks, 'close'):
                chunks.close()
            if number in self.usage_requests:
                self.audit.record('native_token_usage', canonical(self.usage_requests[number]), context)
                save_usage(self.audit.root / 'token_usage.json', self.usage_summary())
            if hasattr(self.audit, 'sync'):
                self.audit.sync()

    def final_response_completed(self):
        return bool(self.response_states) and self.response_states[max(self.response_states)] == 'completed'


class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._forward()

    def do_POST(self):
        self._forward()

    def _forward(self):
        self.connection.settimeout(None)
        started = False

        def status(code, content_type, returned=None):
            nonlocal started
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            for name, value in (returned or {}).items():
                self.send_header(name, value)
            self.send_header('Connection', 'close')
            self.end_headers()
            started = True

        def chunk(value):
            self.wfile.write(value)
            self.wfile.flush()

        try:
            if self.headers.get('Transfer-Encoding') or self.headers.get('Upgrade'):
                raise NativeError('unsupported_transport')
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 <= size <= MAX_INPUT:
                raise NativeError('provider_request_too_large')
            body = self.rfile.read(size)
            if len(body) != size:
                raise NativeError('incomplete_request')
            api_key = self.headers.get('x-goog-api-key') or ''
            self.server.gateway.exchange(self.command, self.path, api_key, body, status, chunk)
        except Exception:
            if not started:
                reason = str(sys.exc_info()[1])
                if reason == 'session_budget_exhausted':
                    status(429, 'application/json')
                    chunk(json.dumps({
                        'error': {
                            'code': 429,
                            'message': 'request limit for this model call reached (session_request_limit); finish earlier.',
                            'status': 'RESOURCE_EXHAUSTED',
                        }
                    }).encode('utf-8'))
                elif reason in {
                    'invalid_endpoint', 'endpoint_not_allowed', 'model_or_endpoint_not_allowed',
                    'invalid_provider_json', 'provider_field_not_allowed', 'hosted_tool_not_allowed',
                    'reasoning_effort_not_allowed', 'reasoning_effort_mismatch', 'invalid_image_data',
                    'remote_image_not_allowed', 'invalid_image_size', 'remote_resource_not_allowed',
                    'opaque_context_not_observed', 'gateway_auth_failed', 'provider_request_too_large',
                }:
                    status(400, 'application/json')
                    chunk(json.dumps({
                        'error': {
                            'code': 400,
                            'message': f'audited_gateway_rejected:{reason}',
                            'status': 'INVALID_ARGUMENT',
                        }
                    }).encode('utf-8'))
                else:
                    status(502, 'application/json')
                    chunk(json.dumps({
                        'error': {
                            'code': 502,
                            'message': f'audited_gateway_rejected:{reason}',
                            'status': 'UNAVAILABLE',
                        }
                    }).encode('utf-8'))
        finally:
            self.close_connection = True


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__('localhost', timeout=None)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def kept_alive_sse(response, interval=15):
    """Transport-only ping frames for long upstream thinking pauses."""
    pending = queue.Queue(maxsize=8)
    stopped = threading.Event()

    def put(value):
        while not stopped.is_set():
            try:
                pending.put(value, timeout=0.1)
                return
            except queue.Full:
                pass

    def read():
        buffer = b''
        try:
            while True:
                chunk = response.read1(8192)
                if not chunk:
                    if buffer:
                        put(buffer)
                    put(None)
                    return
                buffer += chunk
                if len(buffer) > MAX_OUTPUT:
                    raise NativeError('stream_event_too_large')
                while True:
                    boundary = re.search(br'\r?\n\r?\n', buffer)
                    if boundary is None:
                        break
                    put(buffer[:boundary.end()])
                    buffer = buffer[boundary.end():]
        except BaseException as exc:
            put(exc)

    threading.Thread(target=read, daemon=True).start()
    try:
        while True:
            try:
                value = pending.get(timeout=interval)
            except queue.Empty:
                yield b': b601-transport-keepalive\n\n'
                continue
            if value is None:
                return
            if isinstance(value, BaseException):
                raise value
            yield value
    finally:
        stopped.set()


class RelayHandler(BaseHTTPRequestHandler):
    """Runs inside the isolated network namespace, relaying only to /gateway.sock."""

    protocol_version = 'HTTP/1.0'

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._forward()

    def do_POST(self):
        self._forward()

    def _forward(self):
        connection = UnixHTTPConnection('/gateway.sock')
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if self.headers.get('Transfer-Encoding') or not 0 <= size <= MAX_INPUT:
                raise NativeError('invalid_request')
            body = self.rfile.read(size)
            fwd = {'Content-Type': 'application/json'}
            if api_key := self.headers.get('x-goog-api-key'):
                fwd['x-goog-api-key'] = api_key
            connection.request(self.command, self.path, body=body or None, headers=fwd)
            response = connection.getresponse()
            self.send_response(response.status)
            self.send_header('Content-Type', response.getheader('Content-Type', 'application/octet-stream'))
            self.send_header('Connection', 'close')
            self.end_headers()
            if 'text/event-stream' in response.getheader('Content-Type', ''):
                for value in kept_alive_sse(response):
                    self.wfile.write(value)
                    self.wfile.flush()
            else:
                while True:
                    value = response.read1(8192)
                    if not value:
                        break
                    self.wfile.write(value)
                    self.wfile.flush()
        finally:
            connection.close()
            self.close_connection = True


def cli_argv(job, prompt_text, binary):
    """Command line of `agy` inside the sandbox."""
    settings = {
        'modelProvider': 'gemini',
        'allowNonWorkspaceAccess': True,
        'permissions': {'deny': list(DENIED_AGY_TOOLS)},
    }
    argv = [
        binary,
        '-p',
        prompt_text,
        '--model',
        job['model'],
        '--effort',
        job.get('reasoning_effort') or DEFAULT_EFFORT,
        '--output-format',
        'stream-json',
        '--disable-slash-commands',
        '--dangerously-skip-permissions',
        '--settings',
        json.dumps(settings),
    ]
    conversation = job.get('conversation') or {}
    if conversation.get('thread_id'):
        argv += ['--conversation', conversation['thread_id']]
    if job.get('output_schema'):
        argv += ['--json-schema', '/workspace/output-schema.json']
    return argv


def _compose_prompt(job):
    conversation = job.get('conversation') or {}
    resuming = bool(conversation.get('thread_id'))
    parts = []
    if not resuming:
        parts.append(f"[SYSTEM INSTRUCTIONS]\n{job['system']}\n[/SYSTEM INSTRUCTIONS]\n")
    if job.get('output_schema'):
        parts.append('When finished, return your final JSON object via the `finish` tool matching /workspace/output-schema.json.\n')
    parts.append(job['prompt'])
    for index, (name, label) in enumerate(zip(job.get('image_names', []), job.get('image_labels', []))):
        parts.append(f"\nApproved attached image {index} ({label}): /workspace/{name} (inspect visually with read_file)")
    if job.get('context') is not None:
        parts.append('\n\nApproved observation context:\n' + canonical(job['context']).decode())
    return '\n'.join(parts)


def _extract_final_from_events(events_path: Path) -> str:
    last_result = None
    for line in events_path.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get('event') == 'result' and isinstance(ev.get('result'), dict):
            last_result = ev['result']
    if last_result is None or last_result.get('status') != 'SUCCESS':
        raise NativeError('native_final_output_unavailable')
    if last_result.get('structured_output') is not None:
        return json.dumps(last_result['structured_output'], ensure_ascii=False)
    resp = last_result.get('response')
    if not isinstance(resp, str) or not resp:
        raise NativeError('native_final_output_unavailable')
    return resp


def inner_run():
    """Only invoked inside bwrap; has no real credentials."""
    job = json.loads(Path('/workspace/job.json').read_text())
    assert not Path('/home').exists() and not Path('/run/media').exists()
    assert all(name == 'lo' for _, name in socket.if_nameindex())
    limit = file_size_limit(job)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**4, 4 * 1024**4))
    server = HTTPServer(('127.0.0.1', 0), RelayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    if job.get('output_schema'):
        Path('/workspace/output-schema.json').write_text(json.dumps(job['output_schema']))
    prompt_text = _compose_prompt(job)
    argv = cli_argv(job, prompt_text, os.environ.get('B601_NATIVE_BINARY', '/native-agy'))
    child_env = dict(os.environ)
    child_env['GOOGLE_GEMINI_BASE_URL'] = base
    child_env['GEMINI_API_KEY'] = os.environ['B601_DUMMY_GATEWAY_TOKEN']
    child_env.pop('B601_DUMMY_GATEWAY_TOKEN', None)
    try:
        if os.environ.get('B601_RUNTIME_TRACE') == '1':
            argv = ['/usr/bin/strace', '-f', '-s', '180', '-e', 'trace=process,file', '-o', '/workspace/runtime.trace', *argv]
        events_path = Path('/workspace/cli-events.jsonl')
        with events_path.open('wb') as stdout, Path('/workspace/cli-stderr.txt').open('wb') as stderr:
            result = subprocess.run(argv, env=child_env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                    timeout=None, check=False, close_fds=True)
        if result.returncode < 0:
            os.write(2, f'native_cli_killed_by_signal {-result.returncode}\n'.encode())
        if result.returncode == 0 and events_path.is_file():
            try:
                Path('/workspace/final.txt').write_text(_extract_final_from_events(events_path), encoding='utf-8')
            except NativeError:
                pass
        return result.returncode
    finally:
        server.shutdown()
        server.server_close()


def sandbox_command(workspace, gateway_socket, token, *, binary=AGY_BINARY, run_root=None, conversation_home=None):
    source = Path(__file__).resolve()
    providers_src = _CODEX_RUNTIME / 'providers.py'
    command = [
        '/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session',
        '--cap-drop', 'ALL', '--hostname', 'b601-native-agy', '--ro-bind', '/usr', '/usr',
    ]
    for link, target in (('/bin', 'usr/bin'), ('/lib', 'usr/lib'), ('/lib64', 'usr/lib64'), ('/sbin', 'usr/sbin')):
        if Path('/' + target).exists():
            command += ['--symlink', target, link]
    command += [
        '--proc', '/proc', '--dev', '/dev', '--size', '268435456', '--tmpfs', '/tmp',
        '--dir', '/agyhome', '--bind', str(workspace), '/workspace',
        '--ro-bind', str(gateway_socket), '/gateway.sock',
        '--ro-bind', str(source), '/native_agy.py',
        '--ro-bind', str(providers_src), '/providers.py',
        '--ro-bind', str(binary), '/native-agy',
        '--clearenv', '--setenv', 'HOME', '/agyhome',
        '--setenv', 'B601_RUNTIME_TRACE', os.environ.get('B601_RUNTIME_TRACE', '0'),
        '--setenv', 'B601_NATIVE_BINARY', '/native-agy',
        '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'LANG', 'C.UTF-8',
        '--setenv', 'PYTHONPATH', '/', '--setenv', 'B601_DUMMY_GATEWAY_TOKEN', token,
        '--chdir', '/workspace', '--', '/usr/bin/python3', '-B', '/native_agy.py', '--inner-run',
    ]
    if conversation_home is not None:
        at = command.index('/agyhome')
        command[at - 1:at + 1] = ['--bind', str(conversation_home), '/agyhome']
    if run_root is not None:
        if str(_CODEX_RUNTIME) not in sys.path:
            sys.path.insert(0, str(_CODEX_RUNTIME))
        from run_access import mount_args
        from executor import NUMERIC_ROOT, NUMERIC_PACKAGES
        additions = mount_args(run_root)
        additions += [
            '--ro-bind', str((NUMERIC_ROOT / 'python/cpython-3.11.15-linux-x86_64-gnu').resolve()), '/opt/python',
            '--dir', '/opt/packages',
        ]
        for name in NUMERIC_PACKAGES:
            additions += ['--ro-bind', str((NUMERIC_ROOT / 'env/lib/python3.11/site-packages' / name).resolve()), '/opt/packages/' + name]
        run_root_path = Path(run_root)
        skills_dir = run_root_path / 'lib'
        skills_file = skills_dir / 'skills.py'
        pythonpath = '/:/opt/packages:/robot/tools'
        if skills_dir.is_dir() and not skills_dir.is_symlink() and skills_file.is_file() and not skills_file.is_symlink():
            for idx in range(len(command) - 2):
                if command[idx:idx + 3] == ['--symlink', 'usr/lib', '/lib']:
                    lib_mount = ['--tmpfs', '/lib']
                    for sub in ('x86_64-linux-gnu', 'locale', 'terminfo'):
                        if (Path('/usr/lib') / sub).exists():
                            lib_mount += ['--symlink', f'/usr/lib/{sub}', f'/lib/{sub}']
                    lib_mount += ['--ro-bind', str(skills_file.resolve()), '/lib/skills.py', '--remount-ro', '/lib']
                    command[idx:idx + 3] = lib_mount
                    break
            pythonpath = '/:/lib:/opt/packages:/robot/tools'
        additions += ['--setenv', 'PATH', '/opt/python/bin:/usr/bin:/bin', '--setenv', 'PYTHONPATH', pythonpath, '--setenv', 'OPENBLAS_NUM_THREADS', '1']
        pos = command.index('--')
        command[pos:pos] = additions
    return command


def process_tree_rss(root_pid):
    """Host-only conservative sum; never exposed as a model observation."""
    entries = {}
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            values = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
            entries[int(path.parent.name)] = (int(values['PPid']), int(values.get('VmRSS', '0 kB').split()[0]) * 1024)
        except (OSError, ValueError, KeyError):
            continue
    descendants = {root_pid}
    while True:
        found = {pid for pid, (parent, _) in entries.items() if parent in descendants}
        if found <= descendants:
            break
        descendants |= found
    return sum(entries.get(pid, (0, 0))[1] for pid in descendants)


class NativeAgySession:
    def __init__(self, audit_root, *, transport=gemini_transport, auth_loader=load_gemini_key,
                 binary=AGY_BINARY, timeout=None, run_root=None, read_trace=None):
        self.run_root = run_root
        self.read_trace = read_trace
        self.audit_root = Path(audit_root)
        self.transport, self.auth_loader = transport, auth_loader
        if timeout is not None:
            raise ValueError('Native LLM calls have no time limit')
        self.binary, self.timeout = Path(binary), None

    def run(self, value):
        from audit import AuditLog
        from datetime import datetime, timezone
        session = secrets.token_hex(12)
        audit = AuditLog(self.audit_root / session)
        started = time.monotonic()
        timing = {
            'session': session,
            'started_at': datetime.now(timezone.utc).isoformat(),
            'finished_at': None,
            'elapsed_seconds': None,
            'status': 'running',
            'timeout_seconds': None,
        }

        def save():
            target = audit.root / 'call_timing.json'
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                stream.write(canonical(timing))
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(target)

        save()
        audit.record('native_call_started', canonical(timing), {'session': session})
        try:
            result = self._run(value, session, audit)
            timing['status'] = 'completed'
            result.message['call_timing'] = timing
            return result
        except BaseException as exc:
            timing['status'] = 'cancelled' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
            timing['error_type'] = type(exc).__name__
            raise
        finally:
            timing['finished_at'] = datetime.now(timezone.utc).isoformat()
            timing['elapsed_seconds'] = time.monotonic() - started
            save()
            audit.record('native_call_finished', canonical(timing), {'session': session})
            if hasattr(audit, 'sync'):
                audit.sync()

    def _run(self, value, session, audit):
        validate_generate(value)
        if not self.binary.is_file() or not Path('/usr/bin/bwrap').is_file():
            raise NativeError('native_runtime_unavailable')
        audit.record('native_approved_input', canonical(value), {'session': session, 'model': value['model']})
        ipc_root = os.environ.get('B601_NATIVE_IPC_ROOT')
        if ipc_root is None:
            raise NativeError('native_ipc_root_not_configured')
        with tempfile.TemporaryDirectory(prefix='b601-native-agy-') as directory, tempfile.TemporaryDirectory(prefix='cli-', dir=ipc_root) as ipc_directory:
            root = Path(directory)
            gateway_socket = Path(ipc_directory) / 'gateway.sock'
            workspace = root / 'workspace'
            workspace.mkdir(mode=0o700)
            images = []
            for index, image in enumerate(value['images']):
                suffix = {'image/png': 'png', 'image/jpeg': 'jpg', 'image/webp': 'webp'}[image['mime_type']]
                name = f'approved-image-{index}.{suffix}'
                (workspace / name).write_bytes(base64.b64decode(image['data_b64'], validate=True))
                images.append(name)
            job = dict(value, image_names=images, image_labels=[image['label'] for image in value['images']])
            job.pop('images')
            conversation = value.get('conversation')
            conversation_home = None
            if conversation:
                conversation_home = allowed_conversation_home(self.audit_root, conversation['home'])
                conversation_home.mkdir(mode=0o700, exist_ok=True)
                job['conversation'] = {'thread_id': conversation['thread_id']}
            (workspace / 'job.json').write_bytes(canonical(job))
            token = secrets.token_urlsafe(32)
            gateway = UnixHTTPServer(str(gateway_socket), GatewayHandler)
            os.chmod(gateway_socket, 0o600)
            audit.record('native_provider', canonical({'provider': 'agy', 'model': value['model']}), {'session': session})
            gateway.gateway = AuditedGeminiGateway(
                audit,
                value['model'],
                token,
                transport=self.transport,
                auth_loader=self.auth_loader,
                deadline=None,
                reasoning_effort=value.get('reasoning_effort') or DEFAULT_EFFORT,
                max_requests=int(value.get('max_requests') or DEFAULT_MAX_REQUESTS),
            )
            if conversation:
                gateway.gateway.earlier_observed = frozenset(load_observed(self.audit_root))
            thread = threading.Thread(target=gateway.serve_forever, daemon=True)
            thread.start()
            process = None
            try:
                with (root / 'bootstrap.log').open('wb') as log:
                    command = sandbox_command(
                        workspace,
                        gateway_socket,
                        token,
                        binary=self.binary,
                        run_root=self.run_root,
                        conversation_home=conversation_home,
                    )
                    if self.read_trace is not None:
                        command = self.read_trace.wrap(command)
                    process = subprocess.Popen(
                        command,
                        env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'},
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        close_fds=True,
                        start_new_session=True,
                    )
                    while True:
                        try:
                            code = process.wait(timeout=1.0)
                            break
                        except subprocess.TimeoutExpired:
                            if process_tree_rss(process.pid) > 4 * 1024**3:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait()
                                raise NativeError('native_physical_memory_limit')
                collect_exit(
                    audit,
                    session,
                    code,
                    workspace,
                    root / 'bootstrap.log',
                    Path(self.run_root) / 'history' if self.run_root is not None else None,
                )
                if code != 0:
                    raise NativeError('native_cli_failed')
                if not gateway.gateway.final_response_completed():
                    raise NativeError('native_final_model_response_incomplete')
                final = workspace / 'final.txt'
                if not final.is_file() or final.is_symlink() or final.stat().st_size > MAX_OUTPUT:
                    raise NativeError('native_final_output_unavailable')
                text = read_regular_file(final, MAX_OUTPUT).decode('utf-8')
                audit.record('native_final_output', text.encode(), {'session': session})
                usage = gateway.gateway.usage_summary()
                raw = canonical({'text': text, 'audit_session': session, 'usage': usage})
                cid = conversation_thread(workspace / 'cli-events.jsonl')
                message = {
                    'role': 'assistant',
                    'content': text,
                    'audit_session': session,
                    'reasoning_effort': value.get('reasoning_effort') or DEFAULT_EFFORT,
                    'usage': usage,
                    'conversation_id': cid,
                }
                if conversation:
                    state = {
                        'thread_id': cid,
                        'resumed_thread_id': conversation['thread_id'],
                        'opaque_items_known': save_observed(self.audit_root, gateway.gateway.earlier_observed, gateway.gateway.observed_encrypted),
                    }
                    audit.record('native_conversation', canonical(state), {'session': session})
                    message['conversation'] = state
                return ModelResult('agy', value['model'], parse_output(text), text, raw, message)
            finally:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                gateway.shutdown()
                gateway.server_close()
                if self.read_trace is not None:
                    self.read_trace.finish()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inner-run', action='store_true')
    args = parser.parse_args()
    if args.inner_run:
        return inner_run()
    parser.error('Use run_agy.py or NativeAgySession; --inner-run is internal to the sandbox')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())

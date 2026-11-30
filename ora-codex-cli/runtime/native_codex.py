"""Audited native Codex CLI behind a credential-free external namespace.

Host factory -> per-session Unix HTTP gateway -> network-isolated CLI. Only the
host gateway reads the normal ChatGPT auth file; real credentials never enter
Codex's environment, files, command line, or audit. No host fallback exists.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import queue
import resource
import secrets
import signal
import socket
import socketserver
import ssl
import stat
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit

from providers import ImageInput, ModelResult, ProviderError, canonical, parse_output

MODELS = {'gpt-6-astra', 'gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6.2-astra'}   # gpt-6.2-astra: user 2026-11-17 (v0.4.48)
# Second provider line (user instruction 2026-11-10): DeepSeek's OpenAI-compatible /responses endpoint, driven by the
# same sandboxed Codex CLI through the same audited gateway. Only the host-side transport and credential differ.
DEEPSEEK_MODELS = {'deepseek-flash', 'deepseek-v4-pro'}
DEEPSEEK_HOST = 'api.deepseek.com'
DEEPSEEK_KEY_FILE = (Path.home() / '.config/zrh/deepseek.md')
MODELS |= DEEPSEEK_MODELS
EFFORTS = {'low', 'medium', 'high', 'xhigh', 'max', 'ultra'}
# Codex config service_tier value -> provider request value (catalog: 'priority' is named Fast).
SERVICE_TIERS = {'fast': 'priority'}
MAX_INPUT = 64 * 1024 * 1024
MAX_OUTPUT = 16 * 1024 * 1024
# v0.4.34: with single-run memory the CLI keeps one conversation file for the whole task run and appends to it every
# round; each time it shortens its own context it appends the kept history again (about 4 MB a time). Under the 16 MiB
# limit the kernel killed the CLI (SIGXFSZ, seen by the host as exit code 231) on the second shortening, around round 37.
# v0.4.36 (user 2026-11-16: double the limit): 512 MiB.
MAX_CONVERSATION_FILE = 512 * 1024 * 1024


def file_size_limit(job):
    """Largest file the CLI may write: 16 MiB, or 512 MiB when the run keeps its conversation (single-run memory)."""
    return MAX_CONVERSATION_FILE if job.get('conversation') else MAX_OUTPUT
AUTH_FILE = (Path.home() / '.codex/auth.json')
CODEX_BINARY = Path('/usr/lib/chatgpt/resources/codex')
UPSTREAM_HOST = 'chatgpt.com'
UPSTREAM_PREFIX = '/backend-api/codex'


class NativeError(ProviderError):
    pass


def token_usage_summary(requests):
    """Provider-reported counts only. Cached/reasoning counts are subsets."""
    requests = list(requests)
    fields = ('input_tokens', 'cached_input_tokens', 'output_tokens', 'reasoning_tokens', 'total_tokens')
    totals, coverage = {}, {}
    for field in fields:
        known = [r[field] for r in requests if type(r.get(field)) is int and r[field] >= 0]
        totals[field] = sum(known) if known else None
        coverage[field] = len(known) == len(requests)
    return {'source': 'provider response usage; no character-based estimates',
            'requests_attempted': len(requests), 'known_totals': totals,
            'complete_by_field': coverage, 'requests': requests,
            'note': 'cached_input_tokens is included in input_tokens; reasoning_tokens is included in output_tokens. Missing usage is unknown, not zero.'}


def save_usage(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + secrets.token_hex(4) + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(canonical(value) + b'\n'); handle.flush(); os.fsync(handle.fileno())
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


NATIVE_LOGS = ('cli-events.jsonl', 'cli-stderr.txt', 'runtime.trace', 'helper-stderr.txt')


def read_regular_tail(path: Path, limit: int):
    """(last `limit` bytes of a regular file, its size), with the same symlink/FIFO guard as read_regular_file."""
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
            if not chunk: break
            chunks.append(chunk); count += len(chunk)
        return b''.join(chunks), metadata.st_size
    except OSError:
        raise NativeError('untrusted_output_unreadable') from None
    finally:
        if descriptor is not None:
            os.close(descriptor)


def collect_exit(audit, session, code, workspace, bootstrap, history=None, names=NATIVE_LOGS, limit=MAX_OUTPUT):
    """Record how the CLI process ended, then its logs, one file at a time (v0.4.35, Codex review 2026-11-16 R08).

    Until v0.4.34 the logs were read first and the first one over `limit` raised before the exit code and the bootstrap
    diagnostic (which names the signal that killed the CLI) were saved; the temporary folder was then removed. With
    single-run memory the process may write files up to 512 MiB, so a log can pass the 16 MiB collection limit. Now the
    exit code and a bounded diagnostic are saved first; a log that is too large or unreadable is recorded with its size
    and the reason, and the other logs are still collected. Each file is read once. The model's output limit is unchanged.
    Returns the list of logs that were not collected."""
    audit.record('native_process_exit', canonical({'returncode': code}), {'session': session})
    if code != 0:
        try:
            data, size = read_regular_tail(bootstrap, limit)
            if size > limit: data = b'[only the last %d of %d bytes kept]\n' % (limit, size) + data
        except NativeError as exc:
            data = ('bootstrap log not readable: ' + str(exc)).encode()
        audit.record('native_bootstrap_error', data, {'session': session})
    skipped = []
    for name in names:
        path = Path(workspace) / name
        if not os.path.lexists(path): continue
        try:
            data = read_regular_file(path, limit)
        except NativeError as exc:
            try: size = os.lstat(path).st_size
            except OSError: size = None
            skipped.append({'name': name, 'size_bytes': size, 'limit_bytes': limit, 'reason': str(exc)}); continue
        audit.record('native_' + name.replace('.', '_'), data, {'session': session})
        if history is not None:
            (Path(history) / ('native-' + session + '-' + name)).write_bytes(data)
    if skipped:
        audit.record('native_log_not_collected', canonical({'files': skipped}), {'session': session})
    return skipped


def load_chatgpt_auth():
    """Read exactly the explicitly designated normal CLI credential file.

    Never return/print this value through RPC. No discovery, browser cookies,
    credential refresh or credential logging is performed by this component.
    """
    try:
        if AUTH_FILE.is_symlink() or AUTH_FILE.stat().st_size > 1024 * 1024:
            raise ValueError()
        value = json.loads(read_regular_file(AUTH_FILE, 1024 * 1024))
        tokens = value['tokens']
        access, account = tokens['access_token'], tokens.get('account_id')
        if not isinstance(access, str) or not access or '\n' in access or '\r' in access:
            raise ValueError()
        if account is not None and (not isinstance(account, str) or '\n' in account or '\r' in account):
            raise ValueError()
        return access, account
    except (OSError, ValueError, TypeError, KeyError):
        raise NativeError('chatgpt_auth_unavailable') from None


def load_deepseek_key():
    """Read the locally stored DeepSeek API key. Never returned through RPC, logged or written to a run."""
    try:
        if DEEPSEEK_KEY_FILE.is_symlink() or DEEPSEEK_KEY_FILE.stat().st_size > 4096:
            raise ValueError()
        match = re.search(r'sk-[A-Za-z0-9_-]{16,}', read_regular_file(DEEPSEEK_KEY_FILE, 4096).decode('utf-8', 'replace'))
        if not match:
            raise ValueError()
        return match.group(0), None
    except (OSError, ValueError):
        raise NativeError('deepseek_key_unavailable') from None


def deepseek_transport(method, path, body, auth):
    """Exact validated body to api.deepseek.com; the gateway route prefix is dropped. No redirects, no proxy env."""
    token, _ = auth
    route = path[len(UPSTREAM_PREFIX):] if path.startswith(UPSTREAM_PREFIX) else path
    headers = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
               'Accept': 'text/event-stream, application/json', 'User-Agent': 'codex-cli/0.160.0'}
    connection = http.client.HTTPSConnection(DEEPSEEK_HOST, timeout=None, context=ssl.create_default_context())
    try:
        connection.request(method, route, body=body or None, headers=headers)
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
    return response.status, response.getheader('Content-Type', 'application/octet-stream'), chunks()


def provider_for(model):
    """(provider name, transport, credential loader) for an allowed model."""
    if model in DEEPSEEK_MODELS:
        return 'deepseek', deepseek_transport, load_deepseek_key
    return 'codex', upstream_transport, load_chatgpt_auth


def validate_conversation(conversation):
    """Optional continuous conversation (single-run memory). ``home`` is a host directory private to one task run that
    becomes the CLI home inside the sandbox; ``thread_id`` is None for the first round and the CLI thread to resume after."""
    import re
    if not isinstance(conversation, dict) or set(conversation) != {'home', 'thread_id'}:
        raise NativeError('invalid_conversation')
    home, thread = conversation['home'], conversation['thread_id']
    if not isinstance(home, str) or not Path(home).is_absolute() or Path(home).is_symlink():
        raise NativeError('invalid_conversation')
    if thread is not None and (not isinstance(thread, str) or not re.fullmatch(r'[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}', thread)):
        raise NativeError('invalid_conversation')


def allowed_conversation_home(audit_root, home):
    """The only CLI home a call may keep: ``private-cli-home`` next to this session's audit directory (the task run's own
    directory). Any other path, however it is spelled, is refused, so a caller cannot have a host directory mounted."""
    expected = Path(audit_root).resolve().parent / 'private-cli-home'
    if os.path.normpath(home) != home or Path(home).resolve() != expected or expected.is_symlink():
        raise NativeError('conversation_home_not_allowed')
    return expected


def conversation_thread(events_path):
    """Thread id the CLI reported for this call (first thread.started event), or None."""
    try:
        with Path(events_path).open('rb') as stream:
            for line in stream:
                try: event = json.loads(line)
                except ValueError: continue
                if event.get('type') == 'thread.started' and isinstance(event.get('thread_id'), str): return event['thread_id']
    except OSError:
        pass
    return None


def validate_generate(value):
    required = {'model', 'system', 'prompt', 'images', 'episode_id', 'context'}
    if not isinstance(value, dict) or not required <= set(value) or set(value) - required - {'reasoning_effort', 'output_schema', 'service_tier', 'conversation'}:
        raise NativeError('invalid_native_request')
    if 'conversation' in value:
        validate_conversation(value['conversation'])
    if 'reasoning_effort' in value and value['reasoning_effort'] not in EFFORTS:
        raise NativeError('reasoning_effort_not_allowed')
    if 'service_tier' in value and value['service_tier'] not in SERVICE_TIERS:
        raise NativeError('service_tier_not_allowed')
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
        if not data or len(data) > 16 * 1024 * 1024:
            raise NativeError('invalid_native_image')
    if len(canonical(value)) > MAX_INPUT:
        raise NativeError('native_request_too_large')


_VALIDATED_IMAGE_LOCK = threading.Lock()
_VALIDATED_IMAGE_CACHE = {}
_VALIDATED_IMAGE_CACHE_MAX = 4096


def validate_provider_request(method, path, body, model, allowed_encrypted=()):
    """Restrict egress to one model, locally supplied data and local tools."""
    parsed = urlsplit(path)
    if parsed.scheme or parsed.netloc or parsed.fragment:
        raise NativeError('invalid_endpoint')
    route = parsed.path
    if route.startswith(UPSTREAM_PREFIX):
        route = route[len(UPSTREAM_PREFIX):]
    if method == 'GET' and route == '/models':
        if body or (parsed.query and not re.fullmatch(r'client_version=[A-Za-z0-9_.%-]{1,120}', parsed.query)):
            raise NativeError('invalid_models_request')
        return UPSTREAM_PREFIX + route + ('?' + parsed.query if parsed.query else '')
    if method != 'POST' or route not in {'/responses', '/responses/compact'} or parsed.query:
        raise NativeError('endpoint_not_allowed')
    try:
        value = json.loads(body)
    except (ValueError, UnicodeError):
        raise NativeError('invalid_provider_json') from None
    if not isinstance(value, dict) or value.get('model') != model:
        raise NativeError('model_not_allowed')
    allowed = {'model', 'instructions', 'input', 'tools', 'tool_choice', 'parallel_tool_calls',
               'reasoning', 'store', 'stream', 'include', 'prompt_cache_key', 'text', 'truncation',
               'metadata', 'client_metadata', 'service_tier', 'max_output_tokens', 'prompt_cache_retention', 'stream_options'}
    if set(value) - allowed:
        raise NativeError('provider_field_not_allowed')
    if any(key in value for key in ('previous_response_id', 'conversation', 'background')):
        raise NativeError('opaque_server_context_not_allowed')
    if value.get('store', False) is not False:
        raise NativeError('server_storage_not_allowed')
    # Functions/custom grammar tools run locally inside the CLI namespace.
    def validate_tool(tool):
        if not isinstance(tool, dict) or tool.get('type') not in {'function', 'custom', 'namespace'}:
            raise NativeError('hosted_tool_not_allowed')
        if tool['type'] == 'namespace':
            for nested in tool.get('tools', []):
                validate_tool(nested)
    for tool in value.get('tools', []):
        validate_tool(tool)
    def inspect(item):
        if isinstance(item, list):
            for nested in item:
                inspect(nested)
        elif isinstance(item, dict):
            if item.get('type') in {'item_reference', 'input_file', 'file_search', 'mcp_call'}:
                raise NativeError('opaque_input_reference_not_allowed')
            if set(item) == {'id'}:
                raise NativeError('opaque_input_reference_not_allowed')
            for key, nested in item.items():
                if key in {'file_id', 'file_url', 'file_data', 'vector_store_ids', 'server_url'}:
                    raise NativeError('remote_resource_not_allowed')
                if key == 'image_url':
                    if not isinstance(nested, str):
                        raise NativeError('remote_image_not_allowed')
                    try:
                        raw_ascii = nested.encode('ascii')
                    except UnicodeEncodeError:
                        raise NativeError('remote_image_not_allowed') from None
                    digest = hashlib.sha256(raw_ascii).hexdigest()
                    with _VALIDATED_IMAGE_LOCK:
                        cached = digest in _VALIDATED_IMAGE_CACHE
                    if not cached:
                        if not re.fullmatch(r'data:image/(png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}', nested):
                            raise NativeError('remote_image_not_allowed')
                        try:
                            base64.b64decode(nested.split(',', 1)[1], validate=True)
                        except ValueError:
                            raise NativeError('invalid_image_data') from None
                        with _VALIDATED_IMAGE_LOCK:
                            if len(_VALIDATED_IMAGE_CACHE) >= _VALIDATED_IMAGE_CACHE_MAX:
                                _VALIDATED_IMAGE_CACHE.pop(next(iter(_VALIDATED_IMAGE_CACHE)))
                            _VALIDATED_IMAGE_CACHE[digest] = None
                if key == 'encrypted_content' and nested is not None and nested not in allowed_encrypted:
                    raise NativeError('opaque_context_not_observed')
                inspect(nested)
    inspect(value.get('input', []))
    return UPSTREAM_PREFIX + route


#: Session-routing headers passed through the gateway (hand-off task T4). Until then the gateway sent the provider only its
#: own Authorization / Content-Type and returned only Content-Type, so whatever the CLI and the Codex backend use to keep
#: one call's requests on the same cache never crossed it (deposit_coin/formal-5aa2b348: 0 of 62 follow-up requests reused
#: the previous prefix). The names come from the CLI binary's strings, not from documentation: which of them the CLI really
#: sends is recorded per request in the audit (`native_gateway_request_headers`). Only ids the CLI generates for its own
#: session are listed; nothing here carries model-visible content, and the gateway's own credentials always win.
FORWARD_REQUEST_HEADERS = ('session-id', 'thread-id', 'session_id', 'conversation_id', 'x-client-request-id', 'x-codex-turn-state',
                           'x-codex-routing-hint', 'x-codex-window-id')
#: v0.4.11: the first short run (deposit_coin/smoke-c830506f) showed the CLI sends `session-id` and `thread-id` (hyphens), which
#: the first list missed, plus the four headers below. Those four are not forwarded (it is not known what the backend does
#: with them); their values go to the private audit only so that the decision can be made on evidence.
AUDIT_ONLY_REQUEST_HEADERS = ('originator', 'x-codex-beta-features', 'x-codex-turn-metadata', 'x-openai-internal-codex-responses-lite')
FORWARD_RESPONSE_HEADERS = ('x-codex-turn-state', 'x-models-etag', 'x-openai-request-id', 'x-request-id')
#: Never forwarded and never written to the audit with their values, whatever the lists above say.
NEVER_FORWARD = ('authorization', 'chatgpt-account-id', 'cookie', 'set-cookie', 'proxy-authorization', 'content-type', 'content-length',
                 'host', 'connection', 'transfer-encoding', 'upgrade', 'accept', 'user-agent', 'openai-beta')
MAX_HEADER_VALUE = 2048


def select_headers(source, names):
    """Allow-listed headers with plain printable values (no control characters, bounded length); anything else is dropped."""
    chosen = {}
    for name in names:
        if name.lower() in NEVER_FORWARD: continue
        value = source.get(name) if source is not None else None
        if value is None: continue
        value = str(value)
        if 0 < len(value) <= MAX_HEADER_VALUE and all(32 <= ord(c) < 127 for c in value): chosen[name] = value
    return chosen


def other_header_names(source):
    """Names (never values) of the headers that are not forwarded, for the audit."""
    listed = {n.lower() for n in FORWARD_REQUEST_HEADERS + AUDIT_ONLY_REQUEST_HEADERS}
    return sorted({str(name).lower() for name in (source.keys() if source is not None else [])} - listed)


def upstream_transport(method, path, body, auth, headers=None):
    """Exact body to the documented Codex backend; no redirects/proxy env. `headers`: allow-listed session-routing headers
    from the CLI; the gateway's own headers below cannot be overridden by them."""
    token, account = auth
    own = {'Authorization': 'Bearer ' + token, 'Content-Type': 'application/json',
           'Accept': 'text/event-stream, application/json', 'User-Agent': 'codex-cli/0.160.0',
           'OpenAI-Beta': 'responses=experimental'}
    headers = {**select_headers(headers or {}, FORWARD_REQUEST_HEADERS), **own}
    if account:
        headers['ChatGPT-Account-ID'] = account
    connection = http.client.HTTPSConnection(UPSTREAM_HOST, timeout=None, context=ssl.create_default_context())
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
    return (response.status, response.getheader('Content-Type', 'application/octet-stream'), chunks(),
            select_headers(response.headers, FORWARD_RESPONSE_HEADERS))


upstream_transport.accepts_headers = True


#: Model requests allowed inside one model call (one round). Every shell command the CLI runs costs one request.
#: 24 was sized for the Codex models; DeepSeek models take 25-30 small steps per round (v0.4.1 batch: every
#: deepseek-flash run lost rounds to the limit).
DEFAULT_MAX_REQUESTS = {'deepseek': 60}


class ObservedEncrypted:
    """Opaque provider content (encrypted reasoning) the CLI may send back: what this gateway saw in this call, plus, for a
    continuous conversation, what the gateways of the earlier rounds of the same task run saw (kept host-side as SHA-256
    values in ``private-cli-observed.json``; never mounted into the sandbox). Anything else is still rejected."""

    def __init__(self, current, earlier_hashes=()):
        self.current, self.earlier = current, frozenset(earlier_hashes)

    def __contains__(self, value):
        if value in self.current: return True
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
            handle.write(json.dumps(values).encode()); handle.flush(); os.fsync(handle.fileno())
        os.chmod(temporary, 0o644)
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return len(values)


class AuditedGateway:
    def __init__(self, audit, model, token, *, transport=upstream_transport, auth_loader=load_chatgpt_auth,
                 max_requests=24, deadline=None, reasoning_effort=None, service_tier=None):
        self.audit, self.model, self.token = audit, model, token
        self.transport, self.auth_loader = transport, auth_loader
        self.max_requests, self.count = max_requests, 0
        if deadline is not None:
            raise ValueError('Native LLM calls have no deadline')
        self.lock = threading.Lock()
        self.response_states = {}
        self.observed_encrypted = set()
        self.earlier_observed = frozenset()      # SHA-256 of opaque content seen in earlier rounds of one conversation
        self.reasoning_effort = reasoning_effort
        # Requested speed tier (Codex config value) and the provider value the
        # relay must then see on every /responses request.
        self.service_tier = service_tier
        self.usage_requests = {}

    def usage_summary(self):
        return token_usage_summary(self.usage_requests.values())

    def exchange(self, method, path, authorization, body, emit_status, emit_chunk, request_headers=None, other_names=(), audit_only=None):
        if authorization != 'Bearer ' + self.token:
            raise NativeError('gateway_auth_failed')
        if len(body) > MAX_INPUT:
            raise NativeError('provider_request_too_large')
        with self.lock:
            self.count += 1
            number = self.count
        if number > self.max_requests:
            # v0.4.3: leave a record (before, the refusal was invisible in the audit) and name the reason to the CLI.
            self.audit.record('native_gateway_denied', canonical({'code': 'session_budget_exhausted', 'max_requests': self.max_requests}),
                              {'provider': provider_for(self.model)[0], 'model': self.model, 'request_number': number,
                               'method': method, 'route': path[:300]})
            raise NativeError('session_budget_exhausted')
        context = {'provider': provider_for(self.model)[0], 'model': self.model, 'request_number': number,
                   'method': method, 'route': path[:300]}
        self.audit.record('native_gateway_received', body, context)
        try:
            route = validate_provider_request(method, path, body, self.model,
                                              ObservedEncrypted(self.observed_encrypted, self.earlier_observed) if self.earlier_observed else self.observed_encrypted)
            if method == 'POST' and route == UPSTREAM_PREFIX + '/responses' and self.reasoning_effort:
                payload = json.loads(body)
                if payload.get('reasoning', {}).get('effort') != self.reasoning_effort:
                    raise NativeError('reasoning_effort_mismatch')
                for item in payload.get('input', []):
                    if isinstance(item, dict) and item.get('type') == 'configuration_update':
                        if item.get('reasoning', {}).get('effort') != self.reasoning_effort:
                            raise NativeError('reasoning_effort_mismatch')
            if method == 'POST' and route == UPSTREAM_PREFIX + '/responses' and self.service_tier:
                if json.loads(body).get('service_tier') != SERVICE_TIERS[self.service_tier]:
                    raise NativeError('service_tier_mismatch')
        except NativeError as exc:
            self.audit.record('native_gateway_denied', canonical({'code': str(exc)}), context)
            raise
        # Disk failures propagate BEFORE auth loading/network side effects.
        self.audit.record('egress_intent', body, context)
        is_response = method == 'POST' and route == UPSTREAM_PREFIX + '/responses'
        is_compact = method == 'POST' and route == UPSTREAM_PREFIX + '/responses/compact'
        if is_response:
            self.response_states[number] = 'pending'
        auth = self.auth_loader()
        if is_response or is_compact:
            self.usage_requests[number] = {'request_number': number, 'route': route,
                'model': self.model, 'reasoning_effort': json.loads(body).get('reasoning', {}).get('effort'),
                'service_tier': json.loads(body).get('service_tier'),
                'status': 'attempted_usage_unknown'}
            save_usage(self.audit.root / 'token_usage.json', self.usage_summary())
        forwarded = select_headers(request_headers or {}, FORWARD_REQUEST_HEADERS) if getattr(self.transport, 'accepts_headers', False) else {}
        # Values of forwarded headers and the names of everything else the CLI sent; credentials are in neither.
        self.audit.record('native_gateway_request_headers', canonical({'forwarded': forwarded, 'not_forwarded_names': list(other_names),
            'not_forwarded_recorded_for_audit': select_headers(audit_only or {}, AUDIT_ONLY_REQUEST_HEADERS),
            'transport_accepts_headers': bool(getattr(self.transport, 'accepts_headers', False))}), context)
        result = self.transport(method, route, body, auth, headers=forwarded) if getattr(self.transport, 'accepts_headers', False) \
            else self.transport(method, route, body, auth)
        status, content_type, chunks = result[:3]
        returned = select_headers(result[3], FORWARD_RESPONSE_HEADERS) if len(result) > 3 else {}
        self.audit.record('native_response_status', canonical({'status': status, 'content_type': content_type, 'returned_headers': returned}), context)
        if returned: emit_status(status, content_type, returned)
        else: emit_status(status, content_type)
        total = 0
        buffer = b''
        completed = False
        failed = False
        def collect_usage(response):
            if not isinstance(response, dict):
                return
            usage = response.get('usage')
            record = self.usage_requests[number]
            record.update(response_id=response.get('id'), status=response.get('status', 'received'))
            if not isinstance(usage, dict):
                return
            mappings = {'input_tokens': usage.get('input_tokens'),
                        'output_tokens': usage.get('output_tokens'), 'total_tokens': usage.get('total_tokens'),
                        'cached_input_tokens': (usage.get('input_tokens_details') or {}).get('cached_tokens'),
                        'reasoning_tokens': (usage.get('output_tokens_details') or {}).get('reasoning_tokens')}
            for key, value in mappings.items():
                record[key] = value if type(value) is int and value >= 0 else None
        def collect_encrypted(item):
            if isinstance(item, dict):
                value = item.get('encrypted_content')
                if isinstance(value, str):
                    self.observed_encrypted.add(value)
                for value in item.values():
                    collect_encrypted(value)
            elif isinstance(item, list):
                for value in item:
                    collect_encrypted(value)
        try:
            for index, chunk in enumerate(chunks):
                total += len(chunk)
                self.audit.record('native_response_chunk', chunk, dict(context, chunk=index))
                if total > MAX_OUTPUT:
                    raise NativeError('provider_response_budget_exhausted')
                if is_response:
                    buffer += chunk
                    buffer = buffer.replace(b'\r\n', b'\n')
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
                        collect_encrypted(item)
                        if item.get('type') in {'response.completed', 'response.failed', 'response.incomplete'}:
                            collect_usage(item.get('response'))
                        if item.get('type') == 'response.completed' and item.get('response', {}).get('status') == 'completed':
                            completed = True
                        if item.get('type') in {'error', 'response.failed', 'response.incomplete'}:
                            failed = True
                elif is_compact:
                    buffer += chunk
                emit_chunk(chunk)  # Audit must finish before CLI receives bytes.
            if is_response:
                if buffer.strip() not in {b'', b'data: [DONE]'}:
                    failed = True
                self.response_states[number] = 'completed' if completed and not failed and 200 <= status < 300 else 'failed'
                self.audit.record('native_stream_terminal', canonical({'state': self.response_states[number]}), context)
                if self.response_states[number] != 'completed':
                    raise NativeError('incomplete_model_stream')
            elif is_compact:
                try:
                    compact = json.loads(buffer)
                    if not 200 <= status < 300 or not isinstance(compact, dict):
                        raise ValueError()
                except ValueError:
                    raise NativeError('invalid_compaction_response') from None
                collect_encrypted(compact)
                collect_usage(compact)
                self.audit.record('native_compaction_terminal', canonical({'state': 'completed'}), context)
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
            self.server.gateway.exchange(self.command, self.path, self.headers.get('Authorization'), body, status, chunk,
                                         request_headers=select_headers(self.headers, FORWARD_REQUEST_HEADERS),
                                         audit_only=select_headers(self.headers, AUDIT_ONLY_REQUEST_HEADERS),
                                         other_names=[n for n in (self.headers.get('x-relay-other-header-names') or '').split(',') if n]
                                                     or other_header_names(self.headers))
        except Exception:
            if not started:
                import sys as _sys
                reason = str(_sys.exc_info()[1])
                if reason == 'session_budget_exhausted':
                    # Not retryable: the CLI used to reconnect five times into the same refusal.
                    status(400, 'application/json')
                    chunk(b'{"error":{"message":"request limit for this model call reached; the call ends here. '
                          b'Use fewer shell steps per round and return your JSON reply earlier.",'
                          b'"type":"invalid_request_error","code":"session_request_limit"}}')
                else:
                    status(502, 'application/json')
                    chunk(b'{"error":{"message":"audited_gateway_rejected","type":"gateway_error"}}')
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
    """Transport-only ping events; never manufacture model output or completion.

    Frame before inserting keepalives so a ping cannot split an upstream event.
    The original provider bytes are already captured by the host audit gateway.
    """
    pending = queue.Queue(maxsize=8)
    stopped = threading.Event()
    def put(value):
        while not stopped.is_set():
            try:
                pending.put(value, timeout=.1)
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
                yield b'event: b601.transport.keepalive\ndata: {"type":"b601.transport.keepalive"}\n\n'
                continue
            if value is None:
                return
            if isinstance(value, BaseException):
                raise value
            yield value
    finally:
        stopped.set()


class RelayHandler(BaseHTTPRequestHandler):
    """Runs inside the isolated network namespace, relaying only to its socket."""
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
            # T4: allow-listed session-routing headers go to the gateway; the names of the rest go along for the audit only.
            relayed = select_headers(self.headers, FORWARD_REQUEST_HEADERS + AUDIT_ONLY_REQUEST_HEADERS)   # the gateway forwards only the first list
            relayed['x-relay-other-header-names'] = ','.join(other_header_names(self.headers))[:MAX_HEADER_VALUE]
            connection.request(self.command, self.path, body=body or None,
                               headers={**relayed, 'Authorization': self.headers.get('Authorization', ''),
                                        'Content-Type': 'application/json'})
            response = connection.getresponse()
            self.send_response(response.status)
            self.send_header('Content-Type', response.getheader('Content-Type', 'application/octet-stream'))
            for name, value in select_headers(response.headers, FORWARD_RESPONSE_HEADERS).items():
                self.send_header(name, value)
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


def cli_argv(job, base, binary):
    """Command line of the CLI inside the sandbox. Without ``conversation`` in the job it is the same as before v0.4.13."""
    argv = [binary, 'exec', '--ignore-user-config', '--ignore-rules', '--ephemeral',
            '--skip-git-repo-check', '--dangerously-bypass-approvals-and-sandbox', '--json',
            '--color', 'never', '--cd', '/workspace', '--output-last-message', '/workspace/final.txt',
            '--model', job['model']]
    settings = {'model_provider': 'audited', 'model_providers.audited.name': 'Audited isolated Codex',
                'model_catalog_json': '/model-catalog.json',
                'model_providers.audited.base_url': base, 'model_providers.audited.wire_api': 'responses',
                'model_providers.audited.requires_openai_auth': False,
                'model_providers.audited.env_key': 'B601_DUMMY_GATEWAY_TOKEN',
                'model_providers.audited.supports_websockets': False,
                'features.responses_websockets': False, 'features.responses_websockets_v2': False,
                'web_search': 'disabled', 'developer_instructions': job['system']}
    if job['model'].startswith('deepseek'):
        settings.pop('model_catalog_json')  # the catalog describes the Codex models only; the CLI uses its defaults here
    if job.get('reasoning_effort'):
        settings['model_reasoning_effort'] = job['reasoning_effort']
    if job.get('service_tier'):
        settings['service_tier'] = job['service_tier']
    conversation = job.get('conversation')
    resume = conversation.get('thread_id') if conversation else None
    if conversation:
        # Single-run memory: the session is kept in the run's own CLI home; later rounds resume the same thread.
        argv.remove('--ephemeral')
        if resume:
            for flag in ('--color', '--cd'):      # not accepted by `exec resume`; the working directory is already /workspace
                at = argv.index(flag); del argv[at:at + 2]
            argv[2:2] = ['resume', resume]
    for key, value in settings.items():
        argv += ['-c', key + '=' + json.dumps(value)]
    for name in job['image_names']:
        argv += ['--image', '/workspace/' + name]
    if job.get('output_schema'):
        argv += ['--output-schema', '/workspace/output-schema.json']
    argv += ['-']
    return argv


def inner_run():
    """Only invoked by our external sandbox command; has no real credentials."""
    job = json.loads(Path('/workspace/job.json').read_text())
    assert not Path('/home').exists() and not Path('/run/media').exists()
    assert all(name == 'lo' for _, name in socket.if_nameindex())
    limit = file_size_limit(job); resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    # V8 reserves a large sparse address cage. Physical RSS is bounded externally.
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**4, 4 * 1024**4))
    server = HTTPServer(('127.0.0.1', 0), RelayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_address[1]}' + UPSTREAM_PREFIX
    if job.get('output_schema'):
        Path('/workspace/output-schema.json').write_text(json.dumps(job['output_schema']))
    argv = cli_argv(job, base, os.environ.get('B601_NATIVE_BINARY','/native-codex'))
    prompt = job['prompt']
    for index, label in enumerate(job.get('image_labels', [])):
        prompt += f'\nApproved attached image {index}: {label}'
    if job['context'] is not None:
        prompt += '\n\nApproved observation context:\n' + canonical(job['context']).decode()
    try:
        if os.environ.get('B601_RUNTIME_TRACE')=='1':
            argv=['/usr/bin/strace','-f','-s','180','-e','trace=process,file','-o','/workspace/runtime.trace',*argv]
        with Path('/workspace/cli-events.jsonl').open('wb') as stdout, Path('/workspace/cli-stderr.txt').open('wb') as stderr:
            result = subprocess.run(argv, input=prompt.encode(), stdout=stdout, stderr=stderr,
                                    timeout=None, check=False, close_fds=True)
        if result.returncode < 0:   # killed by a signal; say which one (this goes to bootstrap.log, host side only)
            os.write(2, f'native_cli_killed_by_signal {-result.returncode}\n'.encode())
        return result.returncode
    finally:
        server.shutdown()
        server.server_close()


def sandbox_command(workspace, gateway_socket, token, *, binary=CODEX_BINARY, run_root=None, conversation_home=None):
    source = Path(__file__).resolve()
    command = ['/usr/bin/bwrap', '--unshare-all', '--die-with-parent', '--new-session',
               '--cap-drop', 'ALL', '--hostname', 'b601-native-codex', '--ro-bind', '/usr', '/usr']
    for link, target in (('/bin', 'usr/bin'), ('/lib', 'usr/lib'), ('/lib64', 'usr/lib64'), ('/sbin', 'usr/sbin')):
        if Path('/' + target).exists():
            command += ['--symlink', target, link]
    command += ['--proc', '/proc', '--dev', '/dev', '--size', '268435456', '--tmpfs', '/tmp',
                '--dir', '/codexhome', '--bind', str(workspace), '/workspace',
                '--ro-bind', str(gateway_socket), '/gateway.sock',
                '--ro-bind', str(source), '/native_codex.py',
                '--ro-bind', str(source.with_name('providers.py')), '/providers.py',
                '--ro-bind', str(source.with_name('model_catalog.json')), '/model-catalog.json',
                '--ro-bind', str(binary), '/native-codex',
                '--clearenv', '--setenv', 'HOME', '/codexhome', '--setenv', 'CODEX_HOME', '/codexhome',
                '--setenv', 'B601_RUNTIME_TRACE', os.environ.get('B601_RUNTIME_TRACE','0'),
                '--setenv', 'B601_NATIVE_BINARY', str(CODEX_BINARY) if Path(binary)==CODEX_BINARY else '/native-codex',
                '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'LANG', 'C.UTF-8',
                '--setenv', 'PYTHONPATH', '/', '--setenv', 'B601_DUMMY_GATEWAY_TOKEN', token,
                '--chdir', '/workspace', '--', '/usr/bin/python3', '-B', '/native_codex.py', '--inner-run']
    if conversation_home is not None:
        # The CLI home (session files of this task run only) persists between rounds instead of living in the sandbox tmpfs.
        at = command.index('/codexhome'); command[at - 1:at + 1] = ['--bind', str(conversation_home), '/codexhome']
    if os.environ.get('B601_RUNTIME_TRACE')=='1':
        wrapper=Path(workspace)/'helper-wrapper'
        wrapper.write_text('#!/bin/sh\nexec /actual-code-mode-host "$@" 2>> /workspace/helper-stderr.txt\n')
        wrapper.chmod(0o755)
        pos=command.index('--')
        command[pos:pos]=['--ro-bind',str(CODEX_BINARY.with_name('codex-code-mode-host')),'/actual-code-mode-host',
                          '--ro-bind',str(wrapper),str(CODEX_BINARY.with_name('codex-code-mode-host'))]
    if run_root is not None:
        import sys as _sys
        _runtime_dir = str(source.parent)
        if _runtime_dir not in _sys.path:
            _sys.path.insert(0, _runtime_dir)
        from run_access import mount_args
        from executor import NUMERIC_ROOT, NUMERIC_PACKAGES
        additions=mount_args(run_root)
        additions += ['--ro-bind',str((NUMERIC_ROOT/'python/cpython-3.11.15-linux-x86_64-gnu').resolve()),'/opt/python','--dir','/opt/packages']
        for name in NUMERIC_PACKAGES:
            additions += ['--ro-bind',str((NUMERIC_ROOT/'env/lib/python3.11/site-packages'/name).resolve()),'/opt/packages/'+name]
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
        additions += ['--setenv','PYTHONPATH',pythonpath,'--setenv','OPENBLAS_NUM_THREADS','1']
        pos=command.index('--');command[pos:pos]=additions
    return command



def process_tree_rss(root_pid):
    """Host-only conservative sum; never exposed as a model observation."""
    entries={}
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            values=dict(line.split(':',1) for line in path.read_text().splitlines() if ':' in line)
            entries[int(path.parent.name)]=(int(values['PPid']),int(values.get('VmRSS','0 kB').split()[0])*1024)
        except (OSError,ValueError,KeyError):continue
    descendants={root_pid}
    while True:
        found={pid for pid,(parent,_) in entries.items() if parent in descendants}
        if found<=descendants:break
        descendants|=found
    return sum(entries.get(pid,(0,0))[1] for pid in descendants)

class NativeCodexSession:
    def __init__(self, audit_root, *, transport=upstream_transport, auth_loader=load_chatgpt_auth,
                 binary=CODEX_BINARY, timeout=None, run_root=None, read_trace=None):
        self.run_root = run_root
        self.read_trace = read_trace
        self.audit_root = Path(audit_root)
        self.transport, self.auth_loader = transport, auth_loader
        if timeout is not None:
            raise ValueError("Native LLM calls have no time limit")
        self.binary, self.timeout = Path(binary), None

    def run(self, value):
        from audit import AuditLog
        from datetime import datetime, timezone
        session = secrets.token_hex(12)
        audit = AuditLog(self.audit_root / session)
        started = time.monotonic()
        timing = {'session': session, 'started_at': datetime.now(timezone.utc).isoformat(),
                  'finished_at': None, 'elapsed_seconds': None, 'status': 'running',
                  'timeout_seconds': None}
        def save():
            target = audit.root / 'call_timing.json'
            temporary = target.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                stream.write(canonical(timing)); stream.flush(); os.fsync(stream.fileno())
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
        from audit import AuditLog
        validate_generate(value)
        if not self.binary.is_file() or not Path('/usr/bin/bwrap').is_file():
            raise NativeError('native_runtime_unavailable')
        audit.record('native_approved_input', canonical(value), {'session': session, 'model': value['model']})
        ipc_root = os.environ.get('B601_NATIVE_IPC_ROOT')
        if ipc_root is None:
            raise NativeError('native_ipc_root_not_configured')
        with tempfile.TemporaryDirectory(prefix='b601-native-codex-') as directory, tempfile.TemporaryDirectory(prefix='cli-', dir=ipc_root) as ipc_directory:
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
            conversation = value.get('conversation'); conversation_home = None
            if conversation:
                conversation_home = allowed_conversation_home(self.audit_root, conversation['home'])
                conversation_home.mkdir(mode=0o700, exist_ok=True)
                job['conversation'] = {'thread_id': conversation['thread_id']}   # the sandbox never learns the host path
            (workspace / 'job.json').write_bytes(canonical(job))
            token = secrets.token_urlsafe(32)  # Local gateway credential, not account auth.
            gateway = UnixHTTPServer(str(gateway_socket), GatewayHandler)
            os.chmod(gateway_socket, 0o600)
            # A DeepSeek model selects its own transport and key unless the caller injected one (tests).
            provider, transport, auth_loader = provider_for(value['model'])
            if self.transport is not upstream_transport or self.auth_loader is not load_chatgpt_auth:
                transport, auth_loader = self.transport, self.auth_loader
            audit.record('native_provider', canonical({'provider': provider, 'model': value['model']}), {'session': session})
            gateway.gateway = AuditedGateway(audit, value['model'], token, transport=transport,
                                            auth_loader=auth_loader, deadline=None,
                                            reasoning_effort=value.get('reasoning_effort'),
                                            service_tier=value.get('service_tier'),
                                            max_requests=int(value.get('max_requests') or DEFAULT_MAX_REQUESTS.get(provider, 24)))
            if conversation:
                gateway.gateway.earlier_observed = frozenset(load_observed(self.audit_root))
            thread = threading.Thread(target=gateway.serve_forever, daemon=True)
            thread.start()
            process = None
            try:
                with (root / 'bootstrap.log').open('wb') as log:
                    command = sandbox_command(workspace, gateway_socket, token, binary=self.binary, run_root=self.run_root,
                                              conversation_home=conversation_home)
                    if self.read_trace is not None:
                        command = self.read_trace.wrap(command)
                    process = subprocess.Popen(command,
                                               env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'},
                                               stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                               close_fds=True, start_new_session=True)
                    while True:
                        try:
                            code=process.wait(timeout=1.)
                            break
                        except subprocess.TimeoutExpired:
                            if process_tree_rss(process.pid)>4*1024**3:
                                os.killpg(process.pid,signal.SIGKILL);process.wait()
                                raise NativeError('native_physical_memory_limit')
                collect_exit(audit, session, code, workspace, root / 'bootstrap.log',
                             Path(self.run_root)/'history' if self.run_root is not None else None)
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
                message = {'role': 'assistant', 'content': text, 'audit_session': session,
                           'reasoning_effort': value.get('reasoning_effort'),
                           'service_tier': value.get('service_tier'), 'usage': usage}
                if conversation:
                    state = {'thread_id': conversation_thread(workspace / 'cli-events.jsonl'), 'resumed_thread_id': conversation['thread_id'],
                             'opaque_items_known': save_observed(self.audit_root, gateway.gateway.earlier_observed, gateway.gateway.observed_encrypted)}
                    audit.record('native_conversation', canonical(state), {'session': session})
                    message['conversation'] = state
                return ModelResult(provider, value['model'], parse_output(text), text, raw, message)
            finally:
                if process is not None and process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                gateway.shutdown()
                gateway.server_close()
                if self.read_trace is not None:
                    self.read_trace.finish()


class NativeCodexClient:
    def __init__(self, model='gpt-6-astra', socket_path=None, timeout=None, reasoning_effort=None):
        if model not in MODELS:
            raise NativeError('model_not_allowed')
        if timeout is not None:
            raise ValueError('Native LLM calls have no time limit')
        self.model, self.socket_path, self.timeout = model, socket_path or os.environ.get('B601_CODEX_SOCKET', '/codex.sock'), None
        if reasoning_effort is not None and reasoning_effort not in EFFORTS:
            raise NativeError('reasoning_effort_not_allowed')
        self.reasoning_effort = reasoning_effort
    def generate(self, system, prompt, *, images=(), episode_id, context=None):
        value = {'model': self.model, 'system': system, 'prompt': prompt,
                 'episode_id': episode_id, 'context': context,
                 'images': [{'mime_type': image.mime_type, 'data_b64': base64.b64encode(image.data).decode(),
                             'label': image.label} for image in images]}
        if self.reasoning_effort:
            value['reasoning_effort'] = self.reasoning_effort
        validate_generate(value)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout)
            connection.connect(self.socket_path)
            connection.sendall(canonical(value) + b'\n')
            with connection.makefile('rb') as reader:
                raw = reader.readline(MAX_OUTPUT + 1)
        if len(raw) > MAX_OUTPUT:
            raise NativeError('native_result_too_large')
        reply = json.loads(raw)
        if not reply.get('ok'):
            raise NativeError(reply.get('error', 'native_factory_failed'))
        result = reply['result']
        return ModelResult(result['provider'], result['model'], result['output'], result['text'],
                           result['raw_response'].encode(), result['message'])


class FactoryHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(None)
        raw = self.rfile.readline(MAX_INPUT + 1)
        try:
            if len(raw) > MAX_INPUT or not raw.endswith(b'\n'):
                raise NativeError('native_request_too_large')
            value = json.loads(raw)
            result = self.server.session.run(value)
            reply = {'ok': True, 'result': result.as_dict()}
        except NativeError as exc:
            reply = {'ok': False, 'error': str(exc)}
        except Exception:
            reply = {'ok': False, 'error': 'native_factory_failed'}
        self.wfile.write(canonical(reply) + b'\n')
        self.wfile.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', type=Path)
    parser.add_argument('--audit-dir', type=Path)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--inner-run', action='store_true')
    args = parser.parse_args()
    if args.inner_run:
        return inner_run()
    if not args.socket or not args.audit_dir:
        parser.error('--socket and --audit-dir required')
    if args.socket.exists():
        raise NativeError('factory_socket_exists')
    args.socket.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    def cancelled(_signum, _frame):
        raise KeyboardInterrupt('native factory cancelled')
    signal.signal(signal.SIGTERM, cancelled)
    # Sequential factory deliberately bounds native sessions to one at a time.
    with socketserver.UnixStreamServer(str(args.socket), FactoryHandler) as server:
        os.chmod(args.socket, 0o600)
        server.session = NativeCodexSession(args.audit_dir, run_root=args.run_root)
        server.serve_forever()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

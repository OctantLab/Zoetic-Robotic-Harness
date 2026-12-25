"""Policy host, bwrap sandbox, in-memory hash-chain gateway, and local HTTP driver (M02/M03).

Self-contained stdlib implementation with:
1. In-memory request/SSE buffering + SHA-256 image LRU cache + single RunDB transaction per request.
2. Synchronized atomic snapshots of `private-cli-home`, `public/work`, and `public/memory` before each round,
   rolling back all three atomically on 8 GiB RSS guard OOM or upstream transient errors.
3. M02 excludes the union of verified pre-send failures, capacity rejection,
   quota, slot and associated retry delays. Ambiguous delivery remains charged.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib, json, os, re, secrets, shutil, signal, socketserver, stat, subprocess, tempfile, threading, time, uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from zoetic.request_context import CameraHistory, limited, quota_gate
from . import network_timing as network
from .minimax_setup import load_key, HOST as MINIMAX_HOST
from .prompts import output_schema as default_output_schema, validate_turn_output
from .protocol import ALLOWED_AGY_MODELS, ALLOWED_AGY_SUBSCRIPTION_MODELS, ALLOWED_CLI_MODELS, RunConfig
from .sandbox import BWRAP_BINARY, public_sandbox
from .storage import WORKSPACE_ROOT, RunDB, allocate_ipc_dir, write_atomic, write_json_atomic

DEFAULT_CODEX_BINARY = Path("/usr/lib/chatgpt/resources/codex")
DEFAULT_AGY_BINARY = (Path.home() / ".local/bin/agy")
CHATGPT_AUTH_FILE = (Path.home() / ".codex/auth.json")
DEEPSEEK_KEY_FILE = (Path.home() / ".config/zrh/deepseek.md")
GEMINI_KEY_FILE = (Path.home() / ".config/zrh/gemini.md")
UPSTREAM_HOST, DEEPSEEK_HOST, GEMINI_HOST, UPSTREAM_PREFIX = "chatgpt.com", "api.deepseek.com", "generativelanguage.googleapis.com", "/backend-api/codex"
SKIP_THOUGHT_SIGNATURE = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="
DENIED_AGY_TOOLS = ("search_web", "read_url_content", "open_browser_url", "browser_subagent", "search_marketplace")
MAX_INPUT_BYTES, MAX_OUTPUT_BYTES, MAX_CONVERSATION_FILE_BYTES = 64 * 1024**2, 16 * 1024**2, 512 * 1024**2
DEFAULT_RSS_LIMIT_BYTES, DEFAULT_BACKOFF_DELAYS_S = 8 * 1024**3, (2.0, 4.0, 8.0, 16.0, 32.0, 60.0)
FORWARD_REQ_HEADERS = ("session-id", "thread-id", "session_id", "conversation_id", "x-client-request-id", "x-codex-turn-state", "x-codex-routing-hint", "x-codex-window-id")
FORWARD_RESP_HEADERS = ("x-codex-turn-state", "x-models-etag", "x-openai-request-id", "x-request-id")
_DATA_IMAGE_RE = re.compile(r"^data:image/(?:png|jpeg|webp);base64,([A-Za-z0-9+/]+={0,2})$")


class PolicyDriverError(RuntimeError):
    """Raised on unrecoverable policy transport/sandbox failures, preserving monotonic timing."""

    def __init__(self, reason: str, *, model_own_s: float = 0.0, reply_wait_s: float = 0.0, credited_wait_s: float = 0.0):
        super().__init__(reason)
        self.reason, self.model_own_s, self.reply_wait_s, self.credited_wait_s = reason, model_own_s, reply_wait_s, credited_wait_s


class _UpstreamConnectError(RuntimeError):
    pass


class _GatewayDeniedError(RuntimeError):
    pass


@dataclass(frozen=True)
class PolicyTurnResult:
    """Audited outcome of one analysis-execution round."""

    round_idx: int
    output: dict[str, Any]
    raw_text: str
    model_own_s: float
    reply_wait_s: float
    credited_wait_s: float
    conversation_continued: bool
    conversation_restarted: bool
    thread_id: str | None = None
    usage: dict[str, int | None] = field(default_factory=dict)


@runtime_checkable
class PolicyDriver(Protocol):
    def has_active_conversation(self) -> bool: ...
    def run_round(
        self, *, round_idx: int, system_prompt: str, user_prompt: str, image_paths: Sequence[Path] = (),
        output_schema: dict[str, Any] | None = None, rebuild_on_restart: Callable[[], tuple[str, str, Sequence[Path]]] | None = None,
    ) -> PolicyTurnResult: ...
    def close(self) -> None: ...


def _empty_usage() -> dict[str, int | None]:
    return {"input_tokens": None, "cached_tokens": None, "output_tokens": None, "reasoning_tokens": None}


def _int_or_none(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _extract_usage(usage_obj: Any) -> dict[str, int | None]:
    if not isinstance(usage_obj, Mapping):
        return _empty_usage()
    in_det = usage_obj.get("input_tokens_details") or usage_obj.get("prompt_tokens_details") or {}
    out_det = usage_obj.get("output_tokens_details") or usage_obj.get("completion_tokens_details") or {}
    return {
        "input_tokens": _int_or_none(usage_obj.get("input_tokens", usage_obj.get("prompt_tokens"))),
        "cached_tokens": _int_or_none(in_det.get("cached_tokens") if isinstance(in_det, Mapping) else None),
        "output_tokens": _int_or_none(usage_obj.get("output_tokens", usage_obj.get("completion_tokens"))),
        "reasoning_tokens": _int_or_none(out_det.get("reasoning_tokens") if isinstance(out_det, Mapping) else None),
    }


def _merge_round_usage(usages: Sequence[Mapping[str, int | None]]) -> dict[str, int | None]:
    if not usages:
        return _empty_usage()
    return {k: (sum(vals) if (vals := [u[k] for u in usages if u.get(k) is not None]) else None) for k in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens")}


def _is_at_capacity_payload(data: Any) -> bool:
    if not isinstance(data, Mapping):
        return False
    if isinstance(err := data.get("error"), Mapping):
        combined = f"{err.get('code', '')} {err.get('type', '')} {err.get('message', '')}".lower()
        if any(t in combined for t in ("at capacity", "model_at_capacity", "server_is_overloaded")):
            return True
    if data.get("type") in ("error", "response.failed", "response.incomplete"):
        text = json.dumps(data, ensure_ascii=False).lower()
        return any(t in text for t in ("at capacity", "model_at_capacity", "server_is_overloaded"))
    return False


def _parse_model_text(raw_text: str) -> dict[str, Any]:
    candidate = m.group(1).strip() if (m := re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", raw_text.strip())) else raw_text.strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return {"error": "reply_not_valid_json", "detail": str(exc), "raw_text": raw_text}
    ok, problem = validate_turn_output(parsed)
    return parsed if ok else {"error": "reply_schema_invalid", "detail": problem, "parsed": parsed}


class ImageLRUCache:
    """SHA-256 LRU cache avoiding repeated O(N) base64 decoding of historical conversation images."""

    def __init__(self, maxsize: int = 512):
        self.maxsize, self._cache, self._lock, self.hits, self.misses = maxsize, OrderedDict(), threading.Lock(), 0, 0

    def validate_data_url(self, value: Any) -> None:
        url = value.get("url") if isinstance(value, Mapping) and "url" in value else value
        if not isinstance(url, str):
            raise _GatewayDeniedError("remote_image_not_allowed")
        digest = hashlib.sha256(url.encode("utf-8", "surrogatepass")).hexdigest()
        with self._lock:
            if digest in self._cache:
                self._cache.move_to_end(digest)
                self.hits += 1
                return
        if not (m := _DATA_IMAGE_RE.fullmatch(url)):
            raise _GatewayDeniedError("remote_image_not_allowed")
        self._decode_and_cache(digest, m.group(1))

    def validate_inline_image(self, inline_obj: Any) -> None:
        if not isinstance(inline_obj, Mapping) or not set(inline_obj) <= {"mimeType", "data"}:
            raise _GatewayDeniedError("invalid_image_data")
        mime, data_b64 = inline_obj.get("mimeType"), inline_obj.get("data")
        if mime not in ("image/png", "image/jpeg", "image/webp") or not isinstance(data_b64, str):
            raise _GatewayDeniedError("remote_image_not_allowed")
        try:
            raw_ascii = data_b64.encode("ascii")
        except UnicodeEncodeError:
            raise _GatewayDeniedError("invalid_image_data") from None
        digest = hashlib.sha256(mime.encode("ascii") + b":" + raw_ascii).hexdigest()
        with self._lock:
            if digest in self._cache:
                self._cache.move_to_end(digest)
                self.hits += 1
                return
        self._decode_and_cache(digest, raw_ascii)

    def _decode_and_cache(self, digest: str, b64_payload: str | bytes) -> None:
        try:
            raw = base64.b64decode(b64_payload, validate=True)
        except ValueError:
            raise _GatewayDeniedError("invalid_image_data") from None
        if not raw or len(raw) > MAX_OUTPUT_BYTES:
            raise _GatewayDeniedError("invalid_image_size")
        with self._lock:
            self.misses += 1
            self._cache[digest] = len(raw)
            if len(self._cache) > self.maxsize:
                self._cache.popitem(last=False)


def _read_regular_file(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise PolicyDriverError("untrusted_file_not_regular_or_too_large")
        chunks, total = [], 0
        while buf := os.read(fd, min(65536, limit + 1 - total)):
            chunks.append(buf)
            total += len(buf)
            if total > limit:
                raise PolicyDriverError("untrusted_file_too_large")
        return b"".join(chunks)
    finally:
        os.close(fd)


def _load_chatgpt_auth() -> tuple[str, str | None]:
    tokens = json.loads(_read_regular_file(CHATGPT_AUTH_FILE, 1024 * 1024))["tokens"]
    access, account = tokens["access_token"], tokens.get("account_id")
    if not isinstance(access, str) or not access or "\n" in access or "\r" in access:
        raise PolicyDriverError("chatgpt_auth_invalid")
    return access, account if isinstance(account, str) else None


def _load_deepseek_auth() -> tuple[str, str | None]:
    if not (m := re.search(r"sk-[A-Za-z0-9_-]{16,}", _read_regular_file(DEEPSEEK_KEY_FILE, 4096).decode("utf-8", "replace"))):
        raise PolicyDriverError("deepseek_key_unavailable")
    return m.group(0), None


def _extract_gemini_key(raw_text: str) -> str | None:
    if m := re.search(r"AIza[A-Za-z0-9_-]{20,}", raw_text):
        return m.group(0)
    stripped = raw_text.strip()
    if stripped and len(stripped) >= 16 and not any(ch.isspace() or ord(ch) < 32 or ord(ch) >= 127 for ch in stripped):
        return stripped
    return None


def _load_gemini_auth() -> tuple[str, str | None]:
    env_file = os.environ.get("ZOETIC_GEMINI_KEY_FILE")
    candidate = Path(env_file) if env_file else (GEMINI_KEY_FILE if GEMINI_KEY_FILE.exists() else None)
    if candidate is not None:
        if token := _extract_gemini_key(_read_regular_file(candidate, 4096).decode("utf-8", "replace")):
            return token, None
        raise PolicyDriverError("gemini_key_unavailable")
    if token := _extract_gemini_key(os.environ.get("GEMINI_API_KEY", "")):
        return token, None
    raise PolicyDriverError("gemini_key_unavailable")


def _extract_gemini_usage(usage_obj: Any) -> dict[str, int | None]:
    if not isinstance(usage_obj, Mapping):
        return _empty_usage()
    return {
        "input_tokens": _int_or_none(usage_obj.get("promptTokenCount")),
        "cached_tokens": _int_or_none(usage_obj.get("cachedContentTokenCount")),
        "output_tokens": _int_or_none(usage_obj.get("candidatesTokenCount")),
        "reasoning_tokens": _int_or_none(usage_obj.get("thoughtsTokenCount")),
    }


def _is_gemini_capacity_payload(data: Any) -> bool:
    if not isinstance(data, Mapping):
        return False
    err = data.get("error")
    if isinstance(err, Mapping):
        combined = f"{err.get('code', '')} {err.get('status', '')} {err.get('message', '')}".lower()
        return any(t in combined for t in ("resource_exhausted", "at capacity", "model_at_capacity", "overloaded", "unavailable"))
    return False


def _select_headers(src: Mapping[str, Any] | None, allow: Sequence[str]) -> dict[str, str]:
    return {} if not src else {k: str(v) for k in allow if (v := src.get(k)) is not None and 0 < len(str(v)) <= 2048 and all(32 <= ord(c) < 127 for c in str(v))}


def _https_upstream_transport(host: str, drop_prefix: bool, method: str, path: str, body: bytes, auth: tuple[str, str | None], headers: Mapping[str, str] | None = None) -> tuple[int, str, Any, dict[str, str]]:
    token, account = auth
    route = path[len(UPSTREAM_PREFIX):] if (drop_prefix and path.startswith(UPSTREAM_PREFIX)) else path
    hdrs = {**_select_headers(headers, FORWARD_REQ_HEADERS), "Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "text/event-stream, application/json", "User-Agent": "codex-cli/0.160.0"}
    if not drop_prefix:
        hdrs["OpenAI-Beta"] = "responses=experimental"
    if account:
        hdrs["ChatGPT-Account-ID"] = account
    if host == MINIMAX_HOST:
        route = "/v1" + route
    resp, chunks = network.transport(host, method, route, body or None, hdrs)
    return resp.status, resp.getheader("Content-Type", "application/octet-stream"), chunks, _select_headers(resp.headers, FORWARD_RESP_HEADERS)


def _https_gemini_upstream_transport(method: str, path: str, body: bytes, auth: tuple[str, str | None], headers: Mapping[str, str] | None = None) -> tuple[int, str, Any, dict[str, str]]:
    token, _ = auth
    hdrs = {"x-goog-api-key": token, "Content-Type": "application/json", "Accept": "text/event-stream, application/json", "Accept-Encoding": "identity"}
    resp, chunks = network.transport(GEMINI_HOST, method, path, body or None, hdrs)
    return resp.status, resp.getheader("Content-Type", "application/octet-stream"), chunks, {}


class GeminiAuditedGateway:
    """In-memory buffering & SHA-256 hash-chain audit gateway for Gemini API requests from `agy`."""

    def __init__(
        self, *, db: RunDB, round_idx: int, provider: str, model: str, gateway_token: str,
        transport: Callable[..., tuple[int, str, Any, dict[str, str]]], auth_loader: Callable[[], tuple[str, str | None]],
        image_cache: ImageLRUCache, prior_encrypted_hashes: frozenset[str], max_requests: int = 24,
        reasoning_effort: str | None = "high", mono: Callable[[], float] = time.monotonic,
    ):
        self.db, self.round_idx, self.provider, self.model, self.gateway_token = db, round_idx, provider, model, gateway_token
        self.transport, self.auth_loader, self.image_cache = transport, auth_loader, image_cache
        self.prior_encrypted_hashes, self.observed_encrypted_hashes = prior_encrypted_hashes, set[str]()
        self.max_requests, self.reasoning_effort, self._mono = max_requests, reasoning_effort, mono
        self._lock, self.request_count, self.budget_exhausted, self.last_response_completed = threading.Lock(), 0, False, False
        self.upstream_transient_failure: str | None = None
        self.usages: list[dict[str, int | None]] = []

    def _validate_request(self, method: str, path: str, body: bytes) -> tuple[str, bool, bool]:
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or parsed.fragment or method != "POST":
            raise _GatewayDeniedError("endpoint_not_allowed")
        m = re.fullmatch(rf"/v1beta/models/{re.escape(self.model)}:(streamGenerateContent|generateContent|countTokens)", parsed.path)
        if not m:
            raise _GatewayDeniedError("model_or_endpoint_not_allowed")
        action = m.group(1)
        if (action == "streamGenerateContent" and parsed.query not in ("", "alt=sse")) or (action != "streamGenerateContent" and parsed.query):
            raise _GatewayDeniedError("endpoint_not_allowed")
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError):
            raise _GatewayDeniedError("invalid_provider_json") from None
        allowed_top = {"contents", "systemInstruction", "tools", "toolConfig", "generationConfig", "safetySettings"}
        if not isinstance(payload, dict) or set(payload) - allowed_top:
            raise _GatewayDeniedError("provider_field_not_allowed")
        for tool in payload.get("tools", []):
            if not isinstance(tool, dict) or not set(tool) <= {"functionDeclarations"}:
                raise _GatewayDeniedError("hosted_tool_not_allowed")
        if self.reasoning_effort and action in ("streamGenerateContent", "generateContent"):
            t_cfg = (payload.get("generationConfig") or {}).get("thinkingConfig") or {}
            if t_cfg.get("thinkingLevel") != self.reasoning_effort.upper():
                raise _GatewayDeniedError("reasoning_effort_mismatch")

        def _inspect(node: Any) -> None:
            if isinstance(node, list):
                for item in node:
                    _inspect(item)
            elif isinstance(node, dict):
                for k, v in node.items():
                    if k in ("fileData", "fileUri", "executableCode", "codeExecutionResult"):
                        raise _GatewayDeniedError("remote_resource_not_allowed")
                    if k == "inlineData":
                        self.image_cache.validate_inline_image(v)
                    elif k == "thoughtSignature" and v is not None:
                        h = hashlib.sha256(v.encode("utf-8")).hexdigest() if isinstance(v, str) else ""
                        if v != SKIP_THOUGHT_SIGNATURE and h not in self.observed_encrypted_hashes and h not in self.prior_encrypted_hashes:
                            raise _GatewayDeniedError("opaque_context_not_observed")
                    else:
                        _inspect(v)

        _inspect(payload.get("contents", []))
        _inspect(payload.get("systemInstruction"))
        return parsed.path + (f"?{parsed.query}" if parsed.query else ""), action == "streamGenerateContent", action == "generateContent"

    def _collect_signatures(self, item: Any) -> None:
        if isinstance(item, dict):
            if isinstance(sig := item.get("thoughtSignature"), str):
                self.observed_encrypted_hashes.add(hashlib.sha256(sig.encode("utf-8")).hexdigest())
            for v in item.values():
                self._collect_signatures(v)
        elif isinstance(item, list):
            for v in item:
                self._collect_signatures(v)

    def exchange(self, method: str, path: str, auth_header: str | None, body: bytes, emit_status: Callable[[int, str, Mapping[str, str]], None], emit_chunk: Callable[[bytes], None], req_headers: Mapping[str, str] | None = None) -> None:
        t0, http_status, usage, resp_chunks = self._mono(), None, _empty_usage(), list[bytes]()
        pending_id = None

        def _reject(code: int, msg: bytes) -> None:
            nonlocal http_status
            http_status = code
            resp_chunks.append(msg)
            emit_status(code, "application/json", {})
            emit_chunk(msg)

        try:
            key = (req_headers or {}).get("x-goog-api-key") or auth_header
            if key not in (self.gateway_token, f"Bearer {self.gateway_token}") or len(body) > MAX_INPUT_BYTES:
                return _reject(403, b'{"error":{"code":403,"message":"gateway_auth_or_size_denied","status":"PERMISSION_DENIED"}}')
            with self._lock:
                self.request_count += 1
                req_no = self.request_count
            if req_no > self.max_requests:
                self.budget_exhausted = True
                return _reject(400, b'{"error":{"code":400,"message":"request limit for this model call reached; finish earlier.","status":"INVALID_ARGUMENT"}}')
            try:
                route, is_stream, is_unary = self._validate_request(method, path, body)
            except _GatewayDeniedError as exc:
                return _reject(400, json.dumps({"error": {"code": 400, "message": str(exc), "status": "INVALID_ARGUMENT"}}).encode("utf-8"))

            auth = self.auth_loader()
            with self._lock:
                pending_id = self.db.begin_request(self.round_idx, self.provider, self.model, body)
            try:
                status, ctype, chunks, ret_hdrs = self.transport(method, route, body, auth, headers=req_headers)
            except _UpstreamConnectError:
                self.upstream_transient_failure = "pre_first_byte_disconnect"
                emit_status(400, "application/json", {})
                emit_chunk(b'{"error":{"code":400,"message":"upstream_pre_first_byte_disconnect","status":"INVALID_ARGUMENT"}}')
                return

            http_status = status
            if status in (429, 503):
                resp_chunks.extend(chunks)
                self.upstream_transient_failure = f"http_{status}"
                emit_status(400, "application/json", {})
                emit_chunk(b'{"error":{"code":400,"message":"upstream_capacity_abort","status":"INVALID_ARGUMENT"}}')
                return
            if status >= 400:
                resp_chunks.extend(chunks)
                full_err = b"".join(resp_chunks)
                try:
                    if _is_gemini_capacity_payload(json.loads(full_err)):
                        self.upstream_transient_failure = "at_capacity"
                except ValueError:
                    if b"at capacity" in full_err.lower() or b"resource_exhausted" in full_err.lower():
                        self.upstream_transient_failure = "at_capacity"
                emit_status(400 if self.upstream_transient_failure else status, "application/json", ret_hdrs)
                emit_chunk(full_err or b"{}")
                return

            started_emit, sse_buf, completed, failed, total_bytes = False, b"", False, False, 0

            def _inspect_event(ev: Any) -> None:
                nonlocal usage, completed, failed
                self._collect_signatures(ev)
                if isinstance(ev, Mapping):
                    if isinstance(ev.get("usageMetadata"), Mapping):
                        usage = _extract_gemini_usage(ev.get("usageMetadata"))
                    if _is_gemini_capacity_payload(ev):
                        self.upstream_transient_failure, failed = "at_capacity", True
                    elif "error" in ev:
                        failed = True
                    for cand in ev.get("candidates") or []:
                        if isinstance(cand, Mapping) and cand.get("finishReason"):
                            completed = True

            try:
                for chunk in chunks:
                    if not started_emit:
                        emit_status(status, ctype, ret_hdrs)
                        started_emit = True
                    total_bytes += len(chunk)
                    if total_bytes > MAX_OUTPUT_BYTES:
                        failed = True
                        break
                    resp_chunks.append(chunk)
                    if is_stream:
                        sse_buf = (sse_buf + chunk).replace(b"\r\n", b"\n")
                        while b"\n\n" in sse_buf:
                            frame, sse_buf = sse_buf.split(b"\n\n", 1)
                            data_lines = [ln[5:].strip() for ln in frame.splitlines() if ln.startswith(b"data:")]
                            if not data_lines or data_lines == [b"[DONE]"]:
                                continue
                            try:
                                _inspect_event(json.loads(b"\n".join(data_lines)))
                            except ValueError:
                                failed = True
                    emit_chunk(chunk)
                if not started_emit:
                    emit_status(status, ctype, ret_hdrs)
            except _UpstreamConnectError:
                self.upstream_transient_failure = "pre_first_byte_disconnect"
                if not started_emit:
                    emit_status(400, "application/json", {})
                    emit_chunk(b'{"error":{"code":400,"message":"upstream_pre_first_byte_disconnect","status":"INVALID_ARGUMENT"}}')
                return

            if is_stream:
                if sse_buf.strip():
                    data_lines = [ln[5:].strip() for ln in sse_buf.splitlines() if ln.startswith(b"data:")]
                    if data_lines and data_lines != [b"[DONE]"]:
                        try:
                            _inspect_event(json.loads(b"\n".join(data_lines)))
                        except ValueError:
                            failed = True
                    elif not data_lines:
                        failed = True
                self.last_response_completed = bool(completed and not failed and 200 <= status < 300)
            elif is_unary:
                try:
                    _inspect_event(json.loads(b"".join(resp_chunks)))
                except ValueError:
                    failed = True
                self.last_response_completed = bool(completed and not failed and 200 <= status < 300)
            if is_stream or is_unary:
                with self._lock:
                    self.usages.append(usage)
        finally:
            with self._lock:
                self.db.record_model_request(
                    round_idx=self.round_idx, provider=self.provider, model=self.model, http_status=http_status,
                    duration_s=max(0.0, self._mono() - t0), usage=usage, req_bytes=body, resp_bytes=b"".join(resp_chunks), pending_id=pending_id,
                )


class AuditedGateway:
    """In-memory buffering & SHA-256 hash-chain audit gateway writing once per request to RunDB."""

    def __init__(
        self, *, db: RunDB, round_idx: int, provider: str, model: str, gateway_token: str,
        transport: Callable[..., tuple[int, str, Any, dict[str, str]]], auth_loader: Callable[[], tuple[str, str | None]],
        image_cache: ImageLRUCache, prior_encrypted_hashes: frozenset[str], max_requests: int = 24,
        reasoning_effort: str | None = "high", service_tier: str | None = None, mono: Callable[[], float] = time.monotonic,
    ):
        self.db, self.round_idx, self.provider, self.model, self.gateway_token = db, round_idx, provider, model, gateway_token
        self.history: CameraHistory | None = None
        self.quota_exhausted = False
        self.transport, self.auth_loader, self.image_cache = transport, auth_loader, image_cache
        self.prior_encrypted_hashes, self.observed_encrypted_hashes = prior_encrypted_hashes, set[str]()
        self.max_requests, self.reasoning_effort, self.service_tier, self._mono = max_requests, reasoning_effort, service_tier, mono
        self._lock, self.request_count, self.budget_exhausted, self.last_response_completed = threading.Lock(), 0, False, False
        self.upstream_transient_failure: str | None = None
        self.usages: list[dict[str, int | None]] = []

    def _validate_request(self, method: str, path: str, body: bytes) -> tuple[str, bool, bool]:
        parsed = urlsplit(path)
        if parsed.scheme or parsed.netloc or parsed.fragment:
            raise _GatewayDeniedError("invalid_endpoint")
        route = parsed.path[len(UPSTREAM_PREFIX):] if parsed.path.startswith(UPSTREAM_PREFIX) else parsed.path
        if method == "GET" and route == "/models":
            if body or (parsed.query and not re.fullmatch(r"client_version=[A-Za-z0-9_.%-]{1,120}", parsed.query)):
                raise _GatewayDeniedError("invalid_models_request")
            return UPSTREAM_PREFIX + route + (f"?{parsed.query}" if parsed.query else ""), False, False
        if method != "POST" or route not in ("/responses", "/responses/compact") or parsed.query:
            raise _GatewayDeniedError("endpoint_not_allowed")
        try:
            payload = json.loads(body)
        except (ValueError, UnicodeError):
            raise _GatewayDeniedError("invalid_provider_json") from None
        allowed = {"model", "instructions", "input", "tools", "tool_choice", "parallel_tool_calls", "reasoning", "store", "stream", "include", "prompt_cache_key", "text", "truncation", "metadata", "client_metadata", "service_tier", "max_output_tokens", "prompt_cache_retention", "stream_options"}
        if not isinstance(payload, dict) or payload.get("model") != self.model or set(payload) - allowed or payload.get("store", False) is not False:
            raise _GatewayDeniedError("provider_payload_not_allowed")
        for tool in payload.get("tools", []):
            if not isinstance(tool, dict) or tool.get("type") not in ("function", "custom", "namespace"):
                raise _GatewayDeniedError("hosted_tool_not_allowed")
        if route == "/responses" and self.reasoning_effort and not self.model.startswith("deepseek") and payload.get("reasoning", {}).get("effort") != self.reasoning_effort:
            raise _GatewayDeniedError("reasoning_effort_mismatch")
        if route == "/responses" and self.service_tier and payload.get("service_tier") != self.service_tier:
            raise _GatewayDeniedError("service_tier_mismatch")

        def _inspect(node: Any) -> None:
            if isinstance(node, list):
                for item in node:
                    _inspect(item)
            elif isinstance(node, dict):
                if node.get("type") in ("item_reference", "input_file", "file_search", "mcp_call") or set(node) == {"id"}:
                    raise _GatewayDeniedError("opaque_input_reference_not_allowed")
                for k, v in node.items():
                    if k in ("file_id", "file_url", "file_data", "vector_store_ids", "server_url"):
                        raise _GatewayDeniedError("remote_resource_not_allowed")
                    if k == "image_url":
                        self.image_cache.validate_data_url(v)
                    elif k == "encrypted_content" and v is not None:
                        h = hashlib.sha256(v.encode("utf-8")).hexdigest() if isinstance(v, str) else ""
                        if h not in self.observed_encrypted_hashes and h not in self.prior_encrypted_hashes:
                            raise _GatewayDeniedError("opaque_context_not_observed")
                    else:
                        _inspect(v)

        _inspect(payload.get("input", []))
        return UPSTREAM_PREFIX + route, route == "/responses", route == "/responses/compact"

    def _collect_encrypted(self, item: Any) -> None:
        if isinstance(item, dict):
            if isinstance(enc := item.get("encrypted_content"), str):
                self.observed_encrypted_hashes.add(hashlib.sha256(enc.encode("utf-8")).hexdigest())
            for v in item.values():
                self._collect_encrypted(v)
        elif isinstance(item, list):
            for v in item:
                self._collect_encrypted(v)

    def exchange(self, method: str, path: str, auth_header: str | None, body: bytes, emit_status: Callable[[int, str, Mapping[str, str]], None], emit_chunk: Callable[[bytes], None], req_headers: Mapping[str, str] | None = None) -> None:
        t0, http_status, usage, resp_chunks = self._mono(), None, _empty_usage(), list[bytes]()

        original, is_compact = body, False
        pending_id = None

        def _reject(code: int, msg: bytes) -> None:
            nonlocal http_status
            http_status = code
            resp_chunks.append(msg)
            emit_status(code, "application/json", {})
            emit_chunk(msg)

        try:
            if auth_header != f"Bearer {self.gateway_token}" or len(body) > MAX_INPUT_BYTES:
                return _reject(403, b'{"error":{"message":"gateway_auth_or_size_denied","type":"gateway_error"}}')
            with self._lock:
                self.request_count += 1
                req_no = self.request_count
            if req_no > self.max_requests:
                self.budget_exhausted = True
                return _reject(400, b'{"error":{"message":"request limit for this model call reached; return JSON reply earlier.","type":"invalid_request_error","code":"session_request_limit"}}')
            try:
                route, is_resp, is_compact = self._validate_request(method, path, body)
            except _GatewayDeniedError as exc:
                return _reject(400, json.dumps({"error": {"message": str(exc), "type": "invalid_request_error"}}).encode("utf-8"))

            if self.provider == "minimax" and (self.quota_exhausted or quota_gate(self.db)):
                self.quota_exhausted = True
                return _reject(400, b'{"error":{"message":"minimax_quota_2056"}}')
            if is_resp and self.history is not None:
                body = self.history.rewrite(body, MAX_INPUT_BYTES)
            auth = self.auth_loader()
            with self._lock:
                pending_id = self.db.begin_request(self.round_idx, self.provider, self.model, body)
            try:
                status, ctype, chunks, ret_hdrs = self.transport(method, route, body, auth, headers=req_headers)
            except _UpstreamConnectError:
                self.upstream_transient_failure = "pre_first_byte_disconnect"
                emit_status(400, "application/json", {})
                emit_chunk(b'{"error":{"message":"upstream_pre_first_byte_disconnect","type":"invalid_request_error"}}')
                return

            http_status = status
            if self.provider == "minimax" and status >= 400:
                chunks = list(chunks)
                try:
                    if limited(json.loads(b"".join(chunks))):
                        self.quota_exhausted = True
                        resp_chunks.extend(chunks)
                        quota_gate(self.db, latch=True)
                        emit_status(400, "application/json", {})
                        emit_chunk(b'{"error":{"message":"minimax_quota_2056","type":"invalid_request_error"}}')
                        return
                except ValueError:
                    pass
            if status in (429, 503):
                resp_chunks.extend(chunks)
                self.upstream_transient_failure = f"http_{status}"
                emit_status(400, "application/json", {})
                emit_chunk(b'{"error":{"message":"upstream_capacity_abort","type":"invalid_request_error"}}')
                return
            if status >= 400:
                resp_chunks.extend(chunks)
                full_err = b"".join(resp_chunks)
                try:
                    if _is_at_capacity_payload(json.loads(full_err)):
                        self.upstream_transient_failure = "at_capacity"
                except ValueError:
                    if b"at capacity" in full_err.lower():
                        self.upstream_transient_failure = "at_capacity"
                emit_status(400 if self.upstream_transient_failure else status, "application/json", ret_hdrs)
                emit_chunk(full_err or b"{}")
                return

            started_emit, sse_buf, completed, failed, total_bytes = False, b"", False, False, 0
            try:
                for chunk in chunks:
                    if not started_emit:
                        emit_status(status, ctype, ret_hdrs)
                        started_emit = True
                    total_bytes += len(chunk)
                    if total_bytes > MAX_OUTPUT_BYTES:
                        failed = True
                        break
                    resp_chunks.append(chunk)
                    if is_resp:
                        sse_buf = (sse_buf + chunk).replace(b"\r\n", b"\n")
                        while b"\n\n" in sse_buf:
                            frame, sse_buf = sse_buf.split(b"\n\n", 1)
                            data_lines = [ln[5:].strip() for ln in frame.splitlines() if ln.startswith(b"data:")]
                            if not data_lines or data_lines == [b"[DONE]"]:
                                continue
                            try:
                                ev = json.loads(b"\n".join(data_lines))
                            except ValueError:
                                failed = True
                                continue
                            if self.provider == "minimax" and limited(ev):
                                self.quota_exhausted = failed = True
                                quota_gate(self.db, latch=True)
                            self._collect_encrypted(ev)
                            if _is_at_capacity_payload(ev):
                                self.upstream_transient_failure, failed = "at_capacity", True
                            if ev.get("type") in ("response.completed", "response.failed", "response.incomplete"):
                                r_obj = ev.get("response") or {}
                                usage = _extract_usage(r_obj.get("usage"))
                                completed = ev.get("type") == "response.completed" and r_obj.get("status") == "completed"
                                if self.provider == "minimax" and completed and r_obj.get("model") != self.model:
                                    self.model_mismatch = failed = True
                                failed = failed or not completed
                    emit_chunk(chunk)
                if not started_emit:
                    emit_status(status, ctype, ret_hdrs)
            except _UpstreamConnectError:
                self.upstream_transient_failure = "pre_first_byte_disconnect"
                if not started_emit:
                    emit_status(400, "application/json", {})
                    emit_chunk(b'{"error":{"message":"upstream_pre_first_byte_disconnect","type":"invalid_request_error"}}')
                return

            if is_compact:
                try:
                    comp = json.loads(b"".join(resp_chunks))
                    self._collect_encrypted(comp)
                    usage = _extract_usage(comp.get("usage"))
                except ValueError:
                    pass
            elif is_resp:
                self.last_response_completed = bool(completed and not failed and 200 <= status < 300)
            if is_resp or is_compact:
                with self._lock:
                    self.usages.append(usage)
        finally:
            with self._lock:
                self.db.record_model_request(
                    round_idx=self.round_idx, provider=self.provider, model=self.model, http_status=http_status,
                    duration_s=max(0.0, self._mono() - t0), usage=usage, req_bytes=body, resp_bytes=b"".join(resp_chunks), pending_id=pending_id,
                    original=original, compact=is_compact,
                )


class _UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    gateway: AuditedGateway


class _GatewayHTTPHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *args: Any) -> None: pass
    def do_GET(self) -> None: self._handle()
    def do_POST(self) -> None: self._handle()

    def _handle(self) -> None:
        self.connection.settimeout(None)
        started = False

        def emit_status(code: int, ctype: str, hdrs: Mapping[str, str]) -> None:
            nonlocal started
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            for k, v in hdrs.items():
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            started = True

        def emit_chunk(data: bytes) -> None:
            self.wfile.write(data)
            self.wfile.flush()

        try:
            size = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(size) if size > 0 else b""
            hdrs = _select_headers(self.headers, (*FORWARD_REQ_HEADERS, "x-goog-api-key"))
            with network.bind(self.server.gateway):
                self.server.gateway.exchange(self.command, self.path, self.headers.get("Authorization"), body, emit_status, emit_chunk, req_headers=hdrs)  # type: ignore[attr-defined]
        except Exception:
            if not started:
                emit_status(400, "application/json", {})
                emit_chunk(b'{"error":{"message":"gateway_internal_error","type":"gateway_error"}}')
        finally:
            self.close_connection = True


_SANDBOX_RUNNER_SOURCE = """import http.client, json, os, pathlib, resource, socket, subprocess, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
class UnixConn(http.client.HTTPConnection):
    def __init__(self, path): super().__init__('localhost', timeout=None); self.path = path
    def connect(self): self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); self.sock.connect(self.path)
class Relay(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'
    def log_message(self, *a): pass
    def do_GET(self): self._fwd()
    def do_POST(self): self._fwd()
    def _fwd(self):
        conn = UnixConn('/gateway.sock')
        try:
            n = int(self.headers.get('Content-Length', '0'))
            body = self.rfile.read(n) if n > 0 else None
            hdrs = {k: v for k, v in self.headers.items() if k.lower() not in ('host', 'connection', 'content-length')}
            conn.request(self.command, self.path, body=body, headers=hdrs)
            resp = conn.getresponse(); self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in ('connection', 'transfer-encoding'): self.send_header(k, v)
            self.send_header('Connection', 'close'); self.end_headers()
            while ch := resp.read1(8192): self.wfile.write(ch); self.wfile.flush()
        finally: conn.close(); self.close_connection = True
def main():
    assert not pathlib.Path('/home').exists() and not pathlib.Path('/run/media').exists()
    assert all(name == 'lo' for _, name in socket.if_nameindex())
    job = json.loads(pathlib.Path('/workspace/job.json').read_text())
    fsize = 512 * 1024 * 1024 if job.get('single_run_memory') else 16 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize)); resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**4, 4 * 1024**4))
    srv = HTTPServer(('127.0.0.1', 0), Relay); threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}/backend-api/codex'
    argv = [os.environ['ZOETIC_CODEX_BIN'], 'exec', '--ignore-user-config', '--ignore-rules', '--skip-git-repo-check',
            '--dangerously-bypass-approvals-and-sandbox', '--json', '--color', 'never', '--cd', '/workspace',
            '--output-last-message', '/workspace/final.txt', '--model', job['model']]
    if not job.get('single_run_memory'): argv.insert(4, '--ephemeral')
    elif job.get('resume_thread_id'):
        for fl in ('--color', '--cd'): i = argv.index(fl); del argv[i:i+2]
        argv[2:2] = ['resume', job['resume_thread_id']]
    cfg = {'model_provider': 'audited', 'model_providers.audited.name': 'Zoetic Audited Gateway', 'model_providers.audited.base_url': base,
           'model_providers.audited.wire_api': 'responses', 'model_providers.audited.requires_openai_auth': False,
           'model_providers.audited.env_key': 'ZOETIC_GATEWAY_TOKEN', 'model_providers.audited.supports_websockets': False,
           'features.responses_websockets': False, 'features.responses_websockets_v2': False, 'web_search': 'disabled',
           'developer_instructions': job['system_prompt'], 'model_reasoning_effort': job['reasoning_effort']}
    cfg['model_providers.audited.request_max_retries'] = 0
    cfg['model_providers.audited.stream_max_retries'] = 0
    if job['model'] != 'MiniMax-M4' and not job['model'].startswith('deepseek'): cfg['model_catalog_json'] = '/model-catalog.json'
    if job.get('service_tier'): cfg['service_tier'] = job['service_tier']
    for k, v in cfg.items(): argv += ['-c', f'{k}={json.dumps(v)}']
    for img in job['image_names']: argv += ['--image', f'/workspace/{img}']
    if job.get('has_schema'): argv += ['--output-schema', '/workspace/output-schema.json']
    argv.append('-')
    try:
        with open('/workspace/cli-events.jsonl', 'wb') as out, open('/workspace/cli-stderr.txt', 'wb') as err:
            return subprocess.run(argv, input=job['user_prompt'].encode('utf-8'), stdout=out, stderr=err, check=False).returncode
    finally: srv.shutdown(); srv.server_close()
if __name__ == '__main__': raise SystemExit(main())
"""


MODEL_CATALOG = WORKSPACE_ROOT / "work/ora-codex-cli/runtime/model_catalog.json"


def _build_model_catalog_bytes() -> bytes:
    """Use the deployed native CLI's full project-pinned vendor catalog."""
    return MODEL_CATALOG.read_bytes()


def process_tree_rss_bytes(root_pid: int) -> int:
    """Sum VmRSS in bytes across `root_pid` and all recursive child processes."""
    entries: dict[int, tuple[int, int]] = {}
    for status_path in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(ln.split(":", 1) for ln in status_path.read_text().splitlines() if ":" in ln)
            entries[int(status_path.parent.name)] = (int(fields["PPid"]), int(fields.get("VmRSS", "0 kB").split()[0]) * 1024)
        except (OSError, ValueError, KeyError):
            continue
    tree = {root_pid}
    while (children := {pid for pid, (ppid, _) in entries.items() if ppid in tree}) - tree:
        tree |= children
    return sum(entries.get(pid, (0, 0))[1] for pid in tree)


def _strip_symlinks(directory: Path) -> None:
    if directory.is_dir():
        for root, dirs, files in os.walk(directory, followlinks=False):
            for name in dirs + files:
                if (p := Path(root) / name).is_symlink():
                    p.unlink(missing_ok=True)


def _atomic_restore_dir(src: Path, dst: Path) -> None:
    staging, old = dst.parent / f".{dst.name}.staging.{uuid.uuid4().hex[:8]}", dst.parent / f".{dst.name}.old.{uuid.uuid4().hex[:8]}"
    shutil.copytree(src, staging, symlinks=False)
    if dst.exists():
        os.rename(dst, old)
    os.rename(staging, dst)
    shutil.rmtree(old, ignore_errors=True)


class _SandboxedCLIDriverBase:
    """Shared bwrap snapshot/rollback, RSS guard, monotonic timing, and RunDB audit orchestration."""

    _cli_label: str = "cli"

    def _init_sandbox_state(
        self,
        config: RunConfig,
        run_dir: Path,
        db: RunDB,
        *,
        cli_binary: Path,
        rss_limit_bytes: int,
        backoff_delays_s: Sequence[float],
        max_requests: int,
        mono: Callable[[], float],
        sleep_fn: Callable[[float], None],
    ) -> None:
        self.config, self.run_dir, self.db = config.validated(), Path(run_dir).resolve(), db
        self._cli_binary = Path(cli_binary)
        self.rss_limit_bytes, self.backoff_delays_s = rss_limit_bytes, tuple(backoff_delays_s)
        self.max_requests, self._mono, self._sleep, self.image_cache = max_requests, mono, sleep_fn, ImageLRUCache()

        self.public_dir, self.cli_home, self.runtime_dir = self.run_dir / "public", self.run_dir / "private-cli-home", self.run_dir / "runtime"
        self.work_dir, self.memory_dir = self.public_dir / "work", self.public_dir / "memory"
        for d in (self.public_dir / "observations", self.public_dir / "robot", self.public_dir / "task", self.work_dir, self.memory_dir, self.cli_home, self.runtime_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.ipc_dir = allocate_ipc_dir(self.run_dir.name)
        self._session_file, self._observed_file = self.runtime_dir / "cli-session.json", self.runtime_dir / "observed-encrypted.json"
        self._thread_id, self._observed_hashes = self._load_session_thread(), set(self._load_observed())

    def _load_session_thread(self) -> str | None:
        if not self.config.single_run_memory or not self._session_file.is_file():
            return None
        try:
            return tid if isinstance(tid := json.loads(self._session_file.read_text()).get("thread_id"), str) and tid else None
        except Exception:
            return None

    def _load_observed(self) -> list[str]:
        try:
            return [x for x in json.loads(self._observed_file.read_text()) if isinstance(x, str)] if self._observed_file.is_file() else []
        except Exception:
            return []

    def _persist_session(self, thread_id: str | None, round_idx: int) -> None:
        self._thread_id = thread_id
        write_json_atomic(self._session_file, {"thread_id": thread_id, "last_round": round_idx})
        write_json_atomic(self._observed_file, sorted(self._observed_hashes))

    def has_active_conversation(self) -> bool:
        return bool(self.config.single_run_memory and self._thread_id)

    def _take_snapshot(self, round_idx: int) -> tuple[Path, str | None, set[str]]:
        if not self.config.single_run_memory:
            shutil.rmtree(self.cli_home, ignore_errors=True)
            self.cli_home.mkdir(parents=True, exist_ok=True)
        for d in (self.work_dir, self.memory_dir, self.cli_home):
            _strip_symlinks(d)
        snap = self.runtime_dir / f".snap-r{round_idx}"
        shutil.rmtree(snap, ignore_errors=True)
        snap.mkdir(parents=True, exist_ok=True)
        for name, src in (("work", self.work_dir), ("memory", self.memory_dir), ("cli_home", self.cli_home)):
            shutil.copytree(src, snap / name, symlinks=False)
        return snap, self._thread_id, set(self._observed_hashes)

    def _rollback_snapshot(self, snap: Path, saved_tid: str | None, saved_obs: set[str], round_idx: int) -> bool:
        _atomic_restore_dir(snap / "work", self.work_dir)
        _atomic_restore_dir(snap / "memory", self.memory_dir)
        try:
            _atomic_restore_dir(snap / "cli_home", self.cli_home)
            self._observed_hashes = set(saved_obs)
            self._persist_session(saved_tid, round_idx - 1)
            return False
        except OSError:
            shutil.rmtree(self.cli_home, ignore_errors=True)
            self.cli_home.mkdir(parents=True, exist_ok=True)
            self._observed_hashes = set()
            self._persist_session(None, round_idx - 1)
            return saved_tid is not None

    def _make_gateway(self, round_idx: int, token: str) -> Any:
        raise NotImplementedError

    def _build_bwrap_cmd(self, call_ws: Path, sock_path: Path, token: str) -> list[str]:
        raise NotImplementedError

    def _image_hint(self, idx: int, name: str, src_path: Path) -> str:
        return f"\nAttached image {idx}: {src_path.name}"

    @staticmethod
    def _extract_thread_id(events_path: Path) -> str | None:
        raise NotImplementedError

    def run_round(
        self, *, round_idx: int, system_prompt: str, user_prompt: str, image_paths: Sequence[Path] = (),
        output_schema: dict[str, Any] | None = None, rebuild_on_restart: Callable[[], tuple[str, str, Sequence[Path]]] | None = None,
    ) -> PolicyTurnResult:
        if not self._cli_binary.is_file() or not BWRAP_BINARY.is_file():
            raise PolicyDriverError(f"{self._cli_label}_or_bwrap_binary_unavailable")
        schema = default_output_schema() if output_schema is None else output_schema
        snap, saved_tid, saved_obs = self._take_snapshot(round_idx)
        clock = network.Timing(self.runtime_dir, round_idx, self._mono)
        t_round_start, credited_s, oom_retries, transient_retries, restarted = self._mono(), 0.0, 0, 0, False
        cur_sys, cur_user, cur_imgs = system_prompt, user_prompt, list(image_paths)
        attempt = 0

        try:
            while True:
                attempt += 1
                t_attempt, resuming, token = self._mono(), self.has_active_conversation(), secrets.token_urlsafe(32)
                gw = self._make_gateway(round_idx, token)
                gw.timing = clock
                if isinstance(gw, AuditedGateway) and self.config.single_run_memory:
                    if not resuming or not hasattr(self, "_camera_history"):
                        self._camera_history = CameraHistory(self.public_dir)
                    self._camera_history.register(cur_imgs)
                    gw.history = self._camera_history
                with tempfile.TemporaryDirectory(prefix="call-", dir=self.runtime_dir) as ws_tmp, tempfile.TemporaryDirectory(prefix="ipc-", dir=self.ipc_dir) as ipc_tmp:
                    ws, sock_path = Path(ws_tmp), Path(ipc_tmp) / "gateway.sock"
                    img_names, img_lines = [], []
                    for idx, p in enumerate(cur_imgs):
                        name = f"image-{idx}.{p.suffix.lower().lstrip('.') or 'jpg'}"
                        shutil.copyfile(p, ws / name)
                        img_names.append(name)
                        img_lines.append(self._image_hint(idx, name, p))
                    if schema:
                        write_json_atomic(ws / "output-schema.json", schema)
                    write_json_atomic(ws / "job.json", {
                        "model": self.config.model, "system_prompt": cur_sys, "user_prompt": cur_user + "".join(img_lines),
                        "image_names": img_names, "has_schema": bool(schema), "reasoning_effort": "high",
                        "service_tier": "fast" if self.config.speed == "fast" else None,
                        "single_run_memory": self.config.single_run_memory, "resume_thread_id": self._thread_id if resuming else None,
                    })

                    srv = _UnixHTTPServer(str(sock_path), _GatewayHTTPHandler)
                    os.chmod(sock_path, 0o600)
                    srv.gateway = gw
                    threading.Thread(target=srv.serve_forever, daemon=True).start()
                    proc, rss_exceeded = None, False
                    audit = self.runtime_dir / "cli-attempts" / f"round-{round_idx:03d}-attempt-{attempt:02d}"
                    audit.mkdir(parents=True, exist_ok=False)
                    wrapper_log = tempfile.TemporaryFile(dir=self.runtime_dir)
                    from .observation_reads import ObservationReadTrace
                    read_trace = ObservationReadTrace(self.run_dir, round_idx, 'native_cli_strace',
                        public_prefix='/public/observations', images=zip(('/workspace/'+n for n in img_names), cur_imgs))
                    try:
                        proc = subprocess.Popen(read_trace.wrap(self._build_bwrap_cmd(ws, sock_path, token)), stdin=subprocess.DEVNULL, stdout=wrapper_log, stderr=wrapper_log, close_fds=True, start_new_session=True)
                        while True:
                            try:
                                returncode = proc.wait(timeout=0.05)
                                break
                            except subprocess.TimeoutExpired:
                                if process_tree_rss_bytes(proc.pid) > self.rss_limit_bytes:
                                    rss_exceeded, returncode = True, -9
                                    os.killpg(proc.pid, signal.SIGKILL)
                                    proc.wait()
                                    break
                    finally:
                        if proc is not None and proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        srv.shutdown()
                        srv.server_close()
                        credited_s = clock.total()
                        read_trace.finish()
                        wrapper_log.seek(0)
                        diagnostic = wrapper_log.read(MAX_OUTPUT_BYTES)
                        wrapper_log.close()
                        write_atomic(audit / "launcher.log", diagnostic.replace(token.encode(), b"[redacted]"), mode=0o600)
                        for name in ("cli-events.jsonl", "cli-stderr.txt"):
                            if (ws / name).is_file():
                                raw = _read_regular_file(ws / name, MAX_CONVERSATION_FILE_BYTES)
                                write_atomic(audit / name, raw.replace(token.encode(), b"[redacted]"), mode=0o600)
                        write_json_atomic(audit / "attempt.json", {"elapsed_s": self._mono()-t_attempt,
                            "active_conversation": resuming, "exit_code": proc.returncode if proc is not None else None,
                            "rss_limit": rss_exceeded, "upstream_retry": gw.upstream_transient_failure,
                            "request_budget_exhausted": gw.budget_exhausted})

                    if getattr(gw, "quota_exhausted", False):
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError("minimax_quota_2056", model_own_s=max(0., w - credited_s),
                                                reply_wait_s=w, credited_wait_s=credited_s)
                    if rss_exceeded:
                        if self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx) and rebuild_on_restart is not None:
                            cur_sys, cur_user, rebuild_imgs = rebuild_on_restart()
                            cur_imgs, restarted = list(rebuild_imgs), True
                        if oom_retries < 2:
                            oom_retries += 1
                            cur_user += "\nNOTICE: previous CLI attempt exceeded the 8 GiB process-tree RSS limit; /work, /memory, and session state were rolled back."
                            continue
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError("cli_rss_limit_exceeded", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

                    if clock.uncertain or getattr(gw, "model_mismatch", False):
                        w = max(0., self._mono() - t_round_start)
                        reason = "upstream_delivery_unknown" if clock.uncertain else "upstream_model_mismatch"
                        raise PolicyDriverError(reason, model_own_s=max(0., w-credited_s), reply_wait_s=w, credited_wait_s=credited_s)
                    if gw.upstream_transient_failure is not None:
                        if self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx) and rebuild_on_restart is not None:
                            cur_sys, cur_user, rebuild_imgs = rebuild_on_restart()
                            cur_imgs, restarted = list(rebuild_imgs), True
                        if transient_retries < len(self.backoff_delays_s):
                            self._sleep(self.backoff_delays_s[transient_retries])
                            transient_retries += 1
                            clock.record("upstream_retry", getattr(gw, "last_request_start", t_attempt), exclude=True)
                            credited_s = clock.total()
                            continue
                        clock.record("upstream_retry", getattr(gw, "last_request_start", t_attempt), exclude=True)
                        credited_s = clock.total()
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError(f"upstream_transient_exhausted:{gw.upstream_transient_failure}", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

                    if gw.budget_exhausted:
                        self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx)
                        w = max(0.0, self._mono() - t_round_start)
                        return PolicyTurnResult(round_idx, {"error": "session_budget_exhausted", "max_requests": self.max_requests}, "", max(0.0, w - credited_s), w, credited_s, resuming, restarted, self._thread_id, _merge_round_usage(gw.usages))

                    final_path = ws / "final.txt"
                    if returncode != 0 or not gw.last_response_completed or not final_path.is_file():
                        self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx)
                        if resuming and not restarted and gw.request_count == 0 and rebuild_on_restart:
                            saved_tid, saved_obs = None, set()
                            self._observed_hashes.clear()
                            self._persist_session(None, round_idx - 1)
                            cur_sys, cur_user, rebuilt = rebuild_on_restart()
                            cur_imgs, restarted = list(rebuilt), True
                            write_json_atomic(audit / "recovery.json", {"reason": "resume_failed_before_request"})
                            continue
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError(f"{self._cli_label}_failed:rc={returncode}", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

                    raw_text = _read_regular_file(final_path, MAX_OUTPUT_BYTES).decode("utf-8")
                    for d in (self.work_dir, self.memory_dir, self.cli_home):
                        _strip_symlinks(d)
                    reported_tid = self._extract_thread_id(ws / "cli-events.jsonl") or self._thread_id
                    if self.config.single_run_memory:
                        self._observed_hashes |= gw.observed_encrypted_hashes
                        self._persist_session(reported_tid, round_idx)
                    w = max(0.0, self._mono() - t_round_start)
                    return PolicyTurnResult(round_idx, _parse_model_text(raw_text), raw_text, max(0.0, w - credited_s), w, credited_s, resuming, restarted, reported_tid if self.config.single_run_memory else None, _merge_round_usage(gw.usages))
        finally:
            clock.close()
            shutil.rmtree(snap, ignore_errors=True)

    def close(self) -> None:
        shutil.rmtree(self.ipc_dir, ignore_errors=True)


class CodexCLIDriver(_SandboxedCLIDriverBase):
    """Isolated bwrap Codex CLI driver with synchronized workspace/session rollback and single-tx RunDB audit."""

    _cli_label = "codex_cli"

    def __init__(
        self, config: RunConfig, run_dir: Path, db: RunDB, *, codex_binary: Path = DEFAULT_CODEX_BINARY,
        upstream_transport: Callable[..., tuple[int, str, Any, dict[str, str]]] | None = None,
        auth_loader: Callable[[], tuple[str, str | None]] | None = None, rss_limit_bytes: int = DEFAULT_RSS_LIMIT_BYTES,
        backoff_delays_s: Sequence[float] = DEFAULT_BACKOFF_DELAYS_S, max_requests_per_round: int | None = None,
        mono: Callable[[], float] = time.monotonic, sleep_fn: Callable[[float], None] = time.sleep,
    ):
        is_mm = config.model == "MiniMax-M4"
        is_ds = config.model.startswith("deepseek")
        if is_mm and not auth_loader:
            try:
                load_key()
            except (OSError, ValueError):
                raise PolicyDriverError("minimax_key_unavailable") from None
        self.provider = "minimax" if is_mm else "deepseek" if is_ds else "codex"
        self.codex_binary = Path(codex_binary)
        self._transport = upstream_transport or (lambda m, p, b, a, headers=None: _https_upstream_transport(MINIMAX_HOST if is_mm else DEEPSEEK_HOST if is_ds else UPSTREAM_HOST, is_ds or is_mm, m, p, b, a, headers))
        self._auth_loader = auth_loader or (load_key if is_mm else _load_deepseek_auth if is_ds else _load_chatgpt_auth)
        self._init_sandbox_state(
            config, run_dir, db, cli_binary=self.codex_binary, rss_limit_bytes=rss_limit_bytes,
            backoff_delays_s=backoff_delays_s, max_requests=max_requests_per_round or (60 if is_ds else 24),
            mono=mono, sleep_fn=sleep_fn,
        )
        self._runner_file, self._catalog_file = self.runtime_dir / "_sandbox_runner.py", self.runtime_dir / "_model_catalog.json"
        write_atomic(self._runner_file, _SANDBOX_RUNNER_SOURCE)
        write_atomic(self._catalog_file, _build_model_catalog_bytes())

    def _make_gateway(self, round_idx: int, token: str) -> AuditedGateway:
        return AuditedGateway(
            db=self.db, round_idx=round_idx, provider=self.provider, model=self.config.model, gateway_token=token,
            transport=self._transport, auth_loader=self._auth_loader, image_cache=self.image_cache,
            prior_encrypted_hashes=frozenset(self._observed_hashes) if self.config.single_run_memory else frozenset(),
            max_requests=self.max_requests, reasoning_effort="high", service_tier="priority" if self.config.speed == "fast" else None, mono=self._mono,
        )

    def _build_bwrap_cmd(self, call_ws: Path, sock_path: Path, token: str) -> list[str]:
        cmd, path_env, py_path_env = public_sandbox(self.public_dir, include_skills_lib=self.config.include_skills_lib)
        cmd += [
            "--bind", str(self.cli_home), "/codexhome", "--bind", str(call_ws), "/workspace",
            "--ro-bind", str(sock_path), "/gateway.sock", "--ro-bind", str(self._runner_file), "/_sandbox_runner.py",
            "--ro-bind", str(self._catalog_file), "/model-catalog.json", "--ro-bind", str(self.codex_binary), "/native-codex",
        ]
        if self.config.experience_cards_dir and (exp_dir := Path(self.config.experience_cards_dir).resolve()).is_dir():
            cmd += ["--ro-bind", str(exp_dir), "/experience"]
        bin_inside = str(DEFAULT_CODEX_BINARY) if self.codex_binary == DEFAULT_CODEX_BINARY else "/native-codex"
        return cmd + [
            "--clearenv", "--setenv", "HOME", "/codexhome", "--setenv", "CODEX_HOME", "/codexhome",
            "--setenv", "PATH", path_env, "--setenv", "PYTHONPATH", py_path_env, "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "ZOETIC_GATEWAY_TOKEN", token, "--setenv", "ZOETIC_CODEX_BIN", bin_inside,
            "--chdir", "/workspace", "--", "/usr/bin/python3", "-B", "/_sandbox_runner.py",
        ]

    @staticmethod
    def _extract_thread_id(events_path: Path) -> str | None:
        if events_path.is_file():
            for line in events_path.read_bytes().splitlines():
                try:
                    if (ev := json.loads(line)).get("type") == "thread.started" and isinstance(ev.get("thread_id"), str):
                        return ev["thread_id"]
                except ValueError:
                    continue
        return None


_AGY_SANDBOX_RUNNER_SOURCE = """import http.client, json, os, pathlib, resource, socket, subprocess, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
class UnixConn(http.client.HTTPConnection):
    def __init__(self, path): super().__init__('localhost', timeout=None); self.path = path
    def connect(self): self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); self.sock.connect(self.path)
class Relay(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'
    def log_message(self, *a): pass
    def do_GET(self): self._fwd()
    def do_POST(self): self._fwd()
    def _fwd(self):
        conn = UnixConn('/gateway.sock')
        try:
            n = int(self.headers.get('Content-Length', '0'))
            body = self.rfile.read(n) if n > 0 else None
            hdrs = {'Content-Type': 'application/json'}
            if k := self.headers.get('x-goog-api-key'): hdrs['x-goog-api-key'] = k
            conn.request(self.command, self.path, body=body, headers=hdrs)
            resp = conn.getresponse(); self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in ('connection', 'transfer-encoding'): self.send_header(k, v)
            self.send_header('Connection', 'close'); self.end_headers()
            while ch := resp.read1(8192): self.wfile.write(ch); self.wfile.flush()
        finally: conn.close(); self.close_connection = True
def main():
    assert not pathlib.Path('/home').exists() and not pathlib.Path('/run/media').exists()
    assert all(name == 'lo' for _, name in socket.if_nameindex())
    job = json.loads(pathlib.Path('/workspace/job.json').read_text())
    fsize = 512 * 1024 * 1024 if job.get('single_run_memory') else 16 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize)); resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**4, 4 * 1024**4))
    srv = HTTPServer(('127.0.0.1', 0), Relay); threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}'
    parts = []
    if not job.get('resume_thread_id'):
        parts.append(f"[SYSTEM INSTRUCTIONS]\\n{job['system_prompt']}\\n[/SYSTEM INSTRUCTIONS]\\n")
    if job.get('has_schema'):
        parts.append("When finished, return your final JSON object via the `finish` tool matching /workspace/output-schema.json.\\n")
    parts.append(job['user_prompt'])
    settings = {'modelProvider': 'gemini', 'allowNonWorkspaceAccess': True, 'permissions': {'deny': ['search_web', 'read_url_content', 'open_browser_url', 'browser_subagent', 'search_marketplace']}}
    argv = [os.environ['ZOETIC_AGY_BIN'], '-p', '\\n'.join(parts), '--model', job['model'], '--effort', job['reasoning_effort'],
            '--output-format', 'stream-json', '--disable-slash-commands', '--dangerously-skip-permissions', '--settings', json.dumps(settings)]
    if job.get('resume_thread_id'): argv += ['--conversation', job['resume_thread_id']]
    if job.get('has_schema'): argv += ['--json-schema', '/workspace/output-schema.json']
    child_env = dict(os.environ, GOOGLE_GEMINI_BASE_URL=base, GEMINI_API_KEY=os.environ['ZOETIC_GATEWAY_TOKEN'])
    child_env.pop('ZOETIC_GATEWAY_TOKEN', None)
    try:
        events = pathlib.Path('/workspace/cli-events.jsonl')
        with events.open('wb') as out, open('/workspace/cli-stderr.txt', 'wb') as err:
            rc = subprocess.run(argv, env=child_env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, check=False).returncode
        if rc == 0 and events.is_file():
            last_res = None
            for ln in events.read_bytes().splitlines():
                try:
                    ev = json.loads(ln)
                    if ev.get('event') == 'result' and isinstance(ev.get('result'), dict): last_res = ev['result']
                except ValueError: continue
            if last_res and last_res.get('status') == 'SUCCESS':
                if last_res.get('structured_output') is not None:
                    pathlib.Path('/workspace/final.txt').write_text(json.dumps(last_res['structured_output'], ensure_ascii=False), encoding='utf-8')
                elif isinstance(last_res.get('response'), str) and last_res['response']:
                    pathlib.Path('/workspace/final.txt').write_text(last_res['response'], encoding='utf-8')
        return rc
    finally: srv.shutdown(); srv.server_close()
if __name__ == '__main__': raise SystemExit(main())
"""


class AgyCLIDriver(_SandboxedCLIDriverBase):
    """Isolated bwrap Antigravity CLI (`agy`) driver supporting `gemini-4-carbon` and `gemini-4-neon`."""

    _cli_label = "agy_cli"

    def __init__(
        self, config: RunConfig, run_dir: Path, db: RunDB, *, agy_binary: Path = DEFAULT_AGY_BINARY,
        upstream_transport: Callable[..., tuple[int, str, Any, dict[str, str]]] | None = None,
        auth_loader: Callable[[], tuple[str, str | None]] | None = None, rss_limit_bytes: int = DEFAULT_RSS_LIMIT_BYTES,
        backoff_delays_s: Sequence[float] = DEFAULT_BACKOFF_DELAYS_S, max_requests_per_round: int | None = None,
        mono: Callable[[], float] = time.monotonic, sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.provider = "agy"
        self.agy_binary = Path(agy_binary)
        self._transport = upstream_transport or _https_gemini_upstream_transport
        self._auth_loader = auth_loader or _load_gemini_auth
        self._init_sandbox_state(
            config, run_dir, db, cli_binary=self.agy_binary, rss_limit_bytes=rss_limit_bytes,
            backoff_delays_s=backoff_delays_s, max_requests=max_requests_per_round or 24,
            mono=mono, sleep_fn=sleep_fn,
        )
        self._runner_file = self.runtime_dir / "_agy_sandbox_runner.py"
        write_atomic(self._runner_file, _AGY_SANDBOX_RUNNER_SOURCE)

    def _make_gateway(self, round_idx: int, token: str) -> GeminiAuditedGateway:
        return GeminiAuditedGateway(
            db=self.db, round_idx=round_idx, provider=self.provider, model=self.config.model, gateway_token=token,
            transport=self._transport, auth_loader=self._auth_loader, image_cache=self.image_cache,
            prior_encrypted_hashes=frozenset(self._observed_hashes) if self.config.single_run_memory else frozenset(),
            max_requests=self.max_requests, reasoning_effort="high", mono=self._mono,
        )

    def _image_hint(self, idx: int, name: str, src_path: Path) -> str:
        return f"\nAttached image {idx} ({src_path.name}): /workspace/{name} (inspect visually with read_file)"

    def _build_bwrap_cmd(self, call_ws: Path, sock_path: Path, token: str) -> list[str]:
        cmd, path_env, py_path_env = public_sandbox(self.public_dir, include_skills_lib=self.config.include_skills_lib)
        cmd += [
            "--bind", str(self.cli_home), "/agyhome", "--bind", str(call_ws), "/workspace",
            "--ro-bind", str(sock_path), "/gateway.sock", "--ro-bind", str(self._runner_file), "/_agy_sandbox_runner.py",
            "--ro-bind", str(self.agy_binary), "/native-agy",
        ]
        if self.config.experience_cards_dir and (exp_dir := Path(self.config.experience_cards_dir).resolve()).is_dir():
            cmd += ["--ro-bind", str(exp_dir), "/experience"]
        return cmd + [
            "--clearenv", "--setenv", "HOME", "/agyhome",
            "--setenv", "PATH", path_env, "--setenv", "PYTHONPATH", py_path_env, "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "LANG", "C.UTF-8", "--setenv", "ZOETIC_GATEWAY_TOKEN", token, "--setenv", "ZOETIC_AGY_BIN", "/native-agy",
            "--chdir", "/workspace", "--", "/usr/bin/python3", "-B", "/_agy_sandbox_runner.py",
        ]

    @staticmethod
    def _extract_thread_id(events_path: Path) -> str | None:
        if events_path.is_file():
            for line in events_path.read_bytes().splitlines():
                try:
                    ev = json.loads(line)
                    if ev.get("event") == "result" and isinstance((ev.get("result") or {}).get("conversation_id"), str) and ev["result"]["conversation_id"]:
                        return ev["result"]["conversation_id"]
                    if isinstance(ev.get("conversation_id"), str) and ev["conversation_id"]:
                        return ev["conversation_id"]
                except ValueError:
                    continue
        return None


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class LocalHTTPDriver:
    """Loopback OpenAI-compatible VLM driver (127.0.0.1 / localhost) for local 27B/4B models."""

    def __init__(
        self, config: RunConfig, run_dir: Path, db: RunDB, *, backoff_delays_s: Sequence[float] = DEFAULT_BACKOFF_DELAYS_S,
        timeout_s: float = 600.0, mono: Callable[[], float] = time.monotonic, sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.config, self.run_dir, self.db = config.validated(), Path(run_dir).resolve(), db
        self.backoff_delays_s, self.timeout_s, self._mono, self._sleep = tuple(backoff_delays_s), timeout_s, mono, sleep_fn
        self.endpoint = self._validate_loopback_endpoint(self.config.local_endpoint or "")
        self._messages: list[dict[str, Any]] = []

    @staticmethod
    def _validate_loopback_endpoint(raw_url: str) -> str:
        u = urlsplit(raw_url)
        if u.scheme not in ("http", "https") or u.hostname not in ("127.0.0.1", "localhost", "::1") or u.username or u.password or u.query or u.fragment:
            raise ValueError(f"LocalHTTPDriver requires clean loopback http(s) endpoint; got {raw_url!r}")
        base = raw_url.rstrip("/")
        return base if base.endswith("/chat/completions") else f"{base}/chat/completions"

    def has_active_conversation(self) -> bool:
        return bool(self.config.single_run_memory and self._messages)

    def run_round(
        self, *, round_idx: int, system_prompt: str, user_prompt: str, image_paths: Sequence[Path] = (),
        output_schema: dict[str, Any] | None = None, rebuild_on_restart: Callable[[], tuple[str, str, Sequence[Path]]] | None = None,
    ) -> PolicyTurnResult:
        schema = default_output_schema() if output_schema is None else output_schema
        parts: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for idx, p in enumerate(image_paths):
            mime = {"png": "image/png", "webp": "image/webp"}.get(p.suffix.lower().lstrip("."), "image/jpeg")
            parts.append({"type": "text", "text": f"Attached image {idx}: {p.name}"})
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode('ascii')}"}})
        resuming = self.has_active_conversation()
        msgs = [*(list(self._messages) if resuming else [{"role": "system", "content": system_prompt}]), {"role": "user", "content": parts}]
        payload: dict[str, Any] = {"model": self.config.model, "messages": msgs, "stream": False}
        if schema:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "zoetic_turn_output", "strict": True, "schema": schema}}
        req_bytes = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")

        t_round_start, credited_s, retries, opener = self._mono(), 0.0, 0, build_opener(ProxyHandler({}), _NoRedirect())
        while True:
            t_req, http_status, resp_bytes, usage, transient = self._mono(), None, b"", _empty_usage(), None
            pending_id = self.db.begin_request(round_idx, "local_http", self.config.model, req_bytes)
            try:
                req = Request(self.endpoint, data=req_bytes, method="POST", headers={"Content-Type": "application/json", "Accept": "application/json"})
                try:
                    resp = opener.open(req, timeout=self.timeout_s)
                except HTTPError as exc:
                    resp = exc
                except (URLError, TimeoutError, OSError) as exc:
                    transient, resp = f"pre_first_byte_disconnect:{exc}", None
                if resp is not None:
                    with resp:
                        http_status, resp_bytes = resp.code, resp.read(MAX_OUTPUT_BYTES + 1)
                    if http_status in (429, 503):
                        transient = f"http_{http_status}"
                    else:
                        try:
                            if isinstance(parsed_resp := json.loads(resp_bytes), dict):
                                usage = _extract_usage(parsed_resp.get("usage"))
                                if _is_at_capacity_payload(parsed_resp):
                                    transient = "at_capacity"
                        except ValueError:
                            if http_status >= 400 and b"at capacity" in resp_bytes.lower():
                                transient = "at_capacity"
            finally:
                self.db.record_model_request(round_idx=round_idx, provider="local_http", model=self.config.model, http_status=http_status, duration_s=max(0.0, self._mono() - t_req), usage=usage, req_bytes=req_bytes, resp_bytes=resp_bytes, pending_id=pending_id)

            if transient is not None:
                if retries < len(self.backoff_delays_s):
                    self._sleep(self.backoff_delays_s[retries])
                    retries += 1
                    credited_s += max(0.0, self._mono() - t_req)
                    continue
                credited_s += max(0.0, self._mono() - t_req)
                w = max(0.0, self._mono() - t_round_start)
                raise PolicyDriverError(f"local_http_transient_exhausted:{transient}", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

            w = max(0.0, self._mono() - t_round_start)
            own_s = max(0.0, w - credited_s)
            if http_status is None or not (200 <= http_status < 300):
                raise PolicyDriverError(f"local_http_status_{http_status}", model_own_s=own_s, reply_wait_s=w, credited_wait_s=credited_s)
            try:
                if not isinstance(raw_text := json.loads(resp_bytes)["choices"][0]["message"]["content"], str):
                    raise TypeError("content not str")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise PolicyDriverError(f"local_http_malformed_envelope:{exc}", model_own_s=own_s, reply_wait_s=w, credited_wait_s=credited_s) from None
            if self.config.single_run_memory:
                self._messages = [*msgs, {"role": "assistant", "content": raw_text}]
            return PolicyTurnResult(round_idx, _parse_model_text(raw_text), raw_text, own_s, w, credited_s, resuming, False, "local-memory" if self.config.single_run_memory else None, usage)

    def close(self) -> None:
        self._messages.clear()


_AGY_SUBSCRIPTION_DENIED_TOOLS = (
    "search_web",
    "read_url_content",
    "open_browser_url",
    "browser_subagent",
    "search_marketplace",
    "invoke_subagent",
    "define_subagent",
    "swarm",
    "run_workflow",
)
_AGY_SUBSCRIPTION_TRANSIENT_MARKERS = (
    "resource_exhausted",
    "at capacity",
    "model_at_capacity",
    "server_is_overloaded",
    "overloaded",
    "rate limit",
    "ratelimit",
    "quota",
    "unavailable",
    "429",
    "503",
)


def _resolve_keyring_bus_path() -> Path:
    """Resolve the host Linux session D-Bus socket used by `agy` to read its keyring token."""
    raw = os.environ.get("DBUS_SESSION_BUS_ADDRESS", "")
    candidates: list[Path] = []
    for entry in raw.split(";"):
        if entry.startswith("unix:"):
            for kv in entry[5:].split(","):
                if kv.startswith("path=") and (p := kv[5:].strip()):
                    candidates.append(Path(p))
    candidates.append(Path(f"/run/user/{os.getuid()}/bus"))
    for p in candidates:
        try:
            if p.is_socket():
                return p
        except OSError:
            continue
    raise PolicyDriverError("agy_subscription_keyring_bus_unavailable")


def _extract_agy_subscription_usage(raw_usage: Any) -> dict[str, int | None]:
    """Normalize Antigravity CLI `stream-json` usage into Zoetic's RunDB contract.

    In `agy --output-format stream-json`:
    - `input_tokens` is uncached input tokens and `cache_read_tokens` is separate;
    - `output_tokens` already includes `thinking_tokens`;
    - each completed `step_update.usage` is that single step's usage, whereas `result.usage`
      is cumulative across the whole resumed conversation.
    Zoetic `RunDB` defines `cached_tokens <= input_tokens` and preserves missing counts as None.
    """
    if not isinstance(raw_usage, Mapping):
        return _empty_usage()
    raw_in = _int_or_none(raw_usage.get("input_tokens"))
    cached = _int_or_none(raw_usage.get("cache_read_tokens"))
    total_in = (raw_in + (cached or 0)) if raw_in is not None else None
    return {
        "input_tokens": total_in,
        "cached_tokens": cached,
        "output_tokens": _int_or_none(raw_usage.get("output_tokens")),
        "reasoning_tokens": _int_or_none(raw_usage.get("thinking_tokens")),
    }


def _parse_agy_subscription_events(
    events_bytes: bytes, *, resuming: bool,
) -> tuple[str | None, dict[str, Any] | None, list[tuple[float, dict[str, int | None], bytes]], bool]:
    """Return `(conversation_id, last_result, per_step_usages, saw_any_step)` from `cli-events.jsonl`."""
    thread_id: str | None = None
    last_res: dict[str, Any] | None = None
    step_usages: list[tuple[float, dict[str, int | None], bytes]] = []
    saw_step = False
    for line in events_bytes.splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if isinstance(cid := ev.get("conversation_id"), str) and cid:
            thread_id = cid
        kind = ev.get("event")
        if kind == "step_update" and isinstance(su := ev.get("step_update"), dict):
            saw_step = True
            if isinstance(cid2 := su.get("conversation_id"), str) and cid2:
                thread_id = cid2
            if su.get("state") == "DONE" and isinstance(su.get("usage"), dict):
                dur = su.get("duration_seconds")
                step_usages.append((
                    float(dur) if isinstance(dur, (int, float)) else 0.0,
                    _extract_agy_subscription_usage(su["usage"]),
                    line,
                ))
        elif kind == "result" and isinstance(res := ev.get("result"), dict):
            last_res = res
            if isinstance(cid3 := res.get("conversation_id"), str) and cid3:
                thread_id = cid3
    if not step_usages and last_res and last_res.get("status") == "SUCCESS":
        fallback = _extract_agy_subscription_usage(last_res.get("usage")) if not resuming else _empty_usage()
        dur = last_res.get("duration_seconds")
        step_usages.append((
            float(dur) if isinstance(dur, (int, float)) else 0.0,
            fallback,
            json.dumps(last_res, ensure_ascii=False).encode("utf-8"),
        ))
    return thread_id, last_res, step_usages, saw_step


_AGY_SUBSCRIPTION_RUNNER_SOURCE = """import json, os, pathlib, resource, subprocess
def main():
    assert not pathlib.Path('/home').exists() and not pathlib.Path('/run/media').exists()
    job = json.loads(pathlib.Path('/workspace/job.json').read_text())
    fsize = 512 * 1024 * 1024 if job.get('single_run_memory') else 16 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
    resource.setrlimit(resource.RLIMIT_AS, (4 * 1024**4, 4 * 1024**4))
    parts = []
    if not job.get('resume_thread_id'):
        parts.append(f"[SYSTEM INSTRUCTIONS]\\n{job['system_prompt']}\\n[/SYSTEM INSTRUCTIONS]\\n")
    if job.get('has_schema'):
        parts.append("When finished, return your final JSON object via the `finish` tool matching /workspace/output-schema.json.\\n")
    parts.append(job['user_prompt'])
    settings = {
        'allowNonWorkspaceAccess': True,
        'permissions': {'deny': job.get('denied_tools', [])},
    }
    argv = [
        os.environ['ZOETIC_AGY_BIN'],
        '-p', '\\n'.join(parts),
        '--model', job['model'],
        '--output-format', 'stream-json',
        '--disable-slash-commands',
        '--dangerously-skip-permissions',
        '--settings', json.dumps(settings),
    ]
    model_name = str(job['model'])
    if not model_name.endswith(('-low', '-medium', '-high', '-xhigh', '-max')) and job.get('reasoning_effort'):
        argv += ['--effort', job['reasoning_effort']]
    if job.get('resume_thread_id'):
        argv += ['--conversation', job['resume_thread_id']]
    if job.get('has_schema'):
        argv += ['--json-schema', '/workspace/output-schema.json']
    events = pathlib.Path('/workspace/cli-events.jsonl')
    with events.open('wb') as out, open('/workspace/cli-stderr.txt', 'wb') as err:
        rc = subprocess.run(argv, env=dict(os.environ), stdin=subprocess.DEVNULL, stdout=out, stderr=err, check=False).returncode
    if rc == 0 and events.is_file():
        last_res = None
        for ln in events.read_bytes().splitlines():
            try:
                ev = json.loads(ln)
                if ev.get('event') == 'result' and isinstance(ev.get('result'), dict):
                    last_res = ev['result']
            except ValueError:
                continue
        if last_res and last_res.get('status') == 'SUCCESS':
            if last_res.get('structured_output') is not None:
                pathlib.Path('/workspace/final.txt').write_text(json.dumps(last_res['structured_output'], ensure_ascii=False), encoding='utf-8')
            elif isinstance(last_res.get('response'), str) and last_res['response']:
                pathlib.Path('/workspace/final.txt').write_text(last_res['response'], encoding='utf-8')
    return rc
if __name__ == '__main__':
    raise SystemExit(main())
"""


class AgySubscriptionCLIDriver(_SandboxedCLIDriverBase):
    """Bwrap filesystem/PID/IPC-isolated Antigravity CLI (`agy`) driver using the host keyring subscription.

    Unlike `AgyCLIDriver` (`api_key`), `agy` cannot redirect OAuth subscription traffic to a custom HTTP proxy,
    so network namespace sharing (`--share-net`) + host D-Bus keyring socket bind are enabled strictly for `agy`,
    while `/home`, host files, private run artifacts, and external tools remain OS-isolated and denied.
    """

    _cli_label = "agy_subscription_cli"

    def __init__(
        self, config: RunConfig, run_dir: Path, db: RunDB, *, agy_binary: Path = DEFAULT_AGY_BINARY,
        bus_path: Path | None = None, rss_limit_bytes: int = DEFAULT_RSS_LIMIT_BYTES,
        backoff_delays_s: Sequence[float] = DEFAULT_BACKOFF_DELAYS_S, max_requests_per_round: int | None = None,
        mono: Callable[[], float] = time.monotonic, sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.provider = "agy_subscription"
        self.agy_binary = Path(agy_binary)
        self._bus_path = Path(bus_path) if bus_path is not None else _resolve_keyring_bus_path()
        self._init_sandbox_state(
            config, run_dir, db, cli_binary=self.agy_binary, rss_limit_bytes=rss_limit_bytes,
            backoff_delays_s=backoff_delays_s, max_requests=max_requests_per_round or 24,
            mono=mono, sleep_fn=sleep_fn,
        )
        self._runner_file = self.runtime_dir / "_agy_sub_sandbox_runner.py"
        write_atomic(self._runner_file, _AGY_SUBSCRIPTION_RUNNER_SOURCE)

    def _image_hint(self, idx: int, name: str, src_path: Path) -> str:
        return f"\nAttached image {idx} ({src_path.name}): /workspace/{name} (inspect visually with read_file)"

    def _build_bwrap_cmd(self, call_ws: Path, sock_path: Path, token: str) -> list[str]:  # pragma: no cover - overridden signature below
        return self._build_subscription_bwrap_cmd(call_ws)

    def _build_subscription_bwrap_cmd(self, call_ws: Path) -> list[str]:
        cmd, path_env, py_path_env = public_sandbox(self.public_dir, include_skills_lib=self.config.include_skills_lib)
        # Keep mount, PID, IPC, UTS, cgroup, and user namespaces + cap-drop; share only net for native OAuth.
        unshare_idx = cmd.index("--unshare-all")
        cmd.insert(unshare_idx + 1, "--share-net")
        for host_etc in ("/etc/ssl", "/etc/ca-certificates", "/etc/resolv.conf", "/etc/hosts", "/etc/nsswitch.conf"):
            if Path(host_etc).exists():
                cmd += ["--ro-bind", host_etc, host_etc]
        bus_str = str(self._bus_path)
        cmd += [
            "--ro-bind", bus_str, bus_str,
            "--bind", str(self.cli_home), "/agyhome",
            "--bind", str(call_ws), "/workspace",
            "--ro-bind", str(self._runner_file), "/_agy_sub_sandbox_runner.py",
            "--ro-bind", str(self.agy_binary), "/native-agy",
        ]
        if self.config.experience_cards_dir and (exp_dir := Path(self.config.experience_cards_dir).resolve()).is_dir():
            cmd += ["--ro-bind", str(exp_dir), "/experience"]
        return cmd + [
            "--clearenv", "--setenv", "HOME", "/agyhome",
            "--setenv", "PATH", path_env, "--setenv", "PYTHONPATH", py_path_env, "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus_str}",
            "--setenv", "ZOETIC_AGY_BIN", "/native-agy",
            "--chdir", "/workspace", "--", "/usr/bin/python3", "-B", "/_agy_sub_sandbox_runner.py",
        ]

    @staticmethod
    def _detect_transient_error(last_res: dict[str, Any] | None, stderr_bytes: bytes) -> str | None:
        chunks = []
        if isinstance(last_res, dict) and last_res.get("error"):
            chunks.append(str(last_res.get("error")))
        if stderr_bytes:
            chunks.append(stderr_bytes.decode("utf-8", "replace"))
        combined = "\n".join(chunks).lower()
        for marker in _AGY_SUBSCRIPTION_TRANSIENT_MARKERS:
            if marker in combined:
                return f"subscription_{marker.replace(' ', '_')}"
        return None

    def run_round(
        self, *, round_idx: int, system_prompt: str, user_prompt: str, image_paths: Sequence[Path] = (),
        output_schema: dict[str, Any] | None = None, rebuild_on_restart: Callable[[], tuple[str, str, Sequence[Path]]] | None = None,
    ) -> PolicyTurnResult:
        if not self.agy_binary.is_file() or not BWRAP_BINARY.is_file():
            raise PolicyDriverError(f"{self._cli_label}_or_bwrap_binary_unavailable")
        if not self._bus_path.exists():
            raise PolicyDriverError("agy_subscription_keyring_bus_unavailable")
        schema = default_output_schema() if output_schema is None else output_schema
        snap, saved_tid, saved_obs = self._take_snapshot(round_idx)
        t_round_start, credited_s, oom_retries, transient_retries, restarted = self._mono(), 0.0, 0, 0, False
        cur_sys, cur_user, cur_imgs = system_prompt, user_prompt, list(image_paths)
        attempt = 0

        try:
            while True:
                attempt += 1
                t_attempt, resuming = self._mono(), self.has_active_conversation()
                with tempfile.TemporaryDirectory(prefix="call-", dir=self.runtime_dir) as ws_tmp:
                    ws = Path(ws_tmp)
                    img_names, img_lines = [], []
                    for idx, p in enumerate(cur_imgs):
                        name = f"image-{idx}.{p.suffix.lower().lstrip('.') or 'jpg'}"
                        shutil.copyfile(p, ws / name)
                        img_names.append(name)
                        img_lines.append(self._image_hint(idx, name, p))
                    if schema:
                        write_json_atomic(ws / "output-schema.json", schema)
                    job_payload = {
                        "model": self.config.model, "system_prompt": cur_sys, "user_prompt": cur_user + "".join(img_lines),
                        "image_names": img_names, "has_schema": bool(schema), "reasoning_effort": "high",
                        "single_run_memory": self.config.single_run_memory, "resume_thread_id": self._thread_id if resuming else None,
                        "denied_tools": list(_AGY_SUBSCRIPTION_DENIED_TOOLS),
                    }
                    write_json_atomic(ws / "job.json", job_payload)

                    proc, rss_exceeded = None, False
                    audit = self.runtime_dir / "cli-attempts" / f"round-{round_idx:03d}-attempt-{attempt:02d}"
                    audit.mkdir(parents=True, exist_ok=False)
                    wrapper_log = tempfile.TemporaryFile(dir=self.runtime_dir)
                    from .observation_reads import ObservationReadTrace
                    read_trace = ObservationReadTrace(
                        self.run_dir, round_idx, "native_cli_strace",
                        public_prefix="/public/observations", images=zip(("/workspace/" + n for n in img_names), cur_imgs),
                    )
                    try:
                        proc = subprocess.Popen(
                            read_trace.wrap(self._build_subscription_bwrap_cmd(ws)),
                            stdin=subprocess.DEVNULL, stdout=wrapper_log, stderr=wrapper_log, close_fds=True, start_new_session=True,
                        )
                        while True:
                            try:
                                returncode = proc.wait(timeout=0.05)
                                break
                            except subprocess.TimeoutExpired:
                                if process_tree_rss_bytes(proc.pid) > self.rss_limit_bytes:
                                    rss_exceeded, returncode = True, -9
                                    os.killpg(proc.pid, signal.SIGKILL)
                                    proc.wait()
                                    break
                    finally:
                        if proc is not None and proc.poll() is None:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        read_trace.finish()
                        wrapper_log.seek(0)
                        diagnostic = wrapper_log.read(MAX_OUTPUT_BYTES)
                        wrapper_log.close()
                        write_atomic(audit / "launcher.log", diagnostic, mode=0o600)

                    events_bytes = _read_regular_file(ws / "cli-events.jsonl", MAX_CONVERSATION_FILE_BYTES) if (ws / "cli-events.jsonl").is_file() else b""
                    stderr_bytes = _read_regular_file(ws / "cli-stderr.txt", MAX_CONVERSATION_FILE_BYTES) if (ws / "cli-stderr.txt").is_file() else b""
                    if events_bytes:
                        write_atomic(audit / "cli-events.jsonl", events_bytes, mode=0o600)
                    if stderr_bytes:
                        write_atomic(audit / "cli-stderr.txt", stderr_bytes, mode=0o600)

                    reported_tid, last_res, step_usages, saw_step = _parse_agy_subscription_events(events_bytes, resuming=resuming)
                    transient = self._detect_transient_error(last_res, stderr_bytes) if (returncode != 0 or not last_res or last_res.get("status") != "SUCCESS") else None
                    budget_exhausted = len(step_usages) > self.max_requests

                    write_json_atomic(audit / "attempt.json", {
                        "elapsed_s": self._mono() - t_attempt,
                        "active_conversation": resuming,
                        "exit_code": proc.returncode if proc is not None else None,
                        "rss_limit": rss_exceeded,
                        "upstream_retry": transient,
                        "request_budget_exhausted": budget_exhausted,
                        "step_requests": len(step_usages),
                    })

                    if rss_exceeded:
                        if self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx) and rebuild_on_restart is not None:
                            cur_sys, cur_user, rebuild_imgs = rebuild_on_restart()
                            cur_imgs, restarted = list(rebuild_imgs), True
                        if oom_retries < 2:
                            oom_retries += 1
                            cur_user += "\nNOTICE: previous CLI attempt exceeded the 8 GiB process-tree RSS limit; /work, /memory, and session state were rolled back."
                            continue
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError("cli_rss_limit_exceeded", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

                    req_blob = json.dumps(job_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
                    for step_dur, step_usage, resp_line in step_usages[: self.max_requests]:
                        pending_id = self.db.begin_request(round_idx, self.provider, self.config.model, req_blob)
                        self.db.record_model_request(
                            round_idx=round_idx, provider=self.provider, model=self.config.model,
                            http_status=200 if last_res and last_res.get("status") == "SUCCESS" else None,
                            duration_s=step_dur, usage=step_usage,
                            req_bytes=req_blob, resp_bytes=resp_line, pending_id=pending_id,
                        )

                    if transient is not None:
                        if self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx) and rebuild_on_restart is not None:
                            cur_sys, cur_user, rebuild_imgs = rebuild_on_restart()
                            cur_imgs, restarted = list(rebuild_imgs), True
                        if transient_retries < len(self.backoff_delays_s):
                            self._sleep(self.backoff_delays_s[transient_retries])
                            transient_retries += 1
                            credited_s += max(0.0, self._mono() - t_attempt)
                            continue
                        credited_s += max(0.0, self._mono() - t_attempt)
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError(f"upstream_transient_exhausted:{transient}", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

                    round_usage = _merge_round_usage([u for _, u, _ in step_usages[: self.max_requests]])
                    if budget_exhausted:
                        self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx)
                        w = max(0.0, self._mono() - t_round_start)
                        return PolicyTurnResult(round_idx, {"error": "session_budget_exhausted", "max_requests": self.max_requests}, "", max(0.0, w - credited_s), w, credited_s, resuming, restarted, self._thread_id, round_usage)

                    final_path = ws / "final.txt"
                    if returncode != 0 or not last_res or last_res.get("status") != "SUCCESS" or not final_path.is_file():
                        self._rollback_snapshot(snap, saved_tid, saved_obs, round_idx)
                        if resuming and not restarted and not saw_step and rebuild_on_restart:
                            saved_tid, saved_obs = None, set()
                            self._observed_hashes.clear()
                            self._persist_session(None, round_idx - 1)
                            cur_sys, cur_user, rebuilt = rebuild_on_restart()
                            cur_imgs, restarted = list(rebuilt), True
                            write_json_atomic(audit / "recovery.json", {"reason": "resume_failed_before_request"})
                            continue
                        w = max(0.0, self._mono() - t_round_start)
                        raise PolicyDriverError(f"{self._cli_label}_failed:rc={returncode}", model_own_s=max(0.0, w - credited_s), reply_wait_s=w, credited_wait_s=credited_s)

                    raw_text = _read_regular_file(final_path, MAX_OUTPUT_BYTES).decode("utf-8")
                    for d in (self.work_dir, self.memory_dir, self.cli_home):
                        _strip_symlinks(d)
                    active_tid = reported_tid or self._thread_id
                    if self.config.single_run_memory:
                        self._persist_session(active_tid, round_idx)
                    w = max(0.0, self._mono() - t_round_start)
                    return PolicyTurnResult(round_idx, _parse_model_text(raw_text), raw_text, max(0.0, w - credited_s), w, credited_s, resuming, restarted, active_tid if self.config.single_run_memory else None, round_usage)
        finally:
            shutil.rmtree(snap, ignore_errors=True)


def create_policy_driver(config: RunConfig, run_dir: Path, db: RunDB) -> PolicyDriver:
    """Create the configured PolicyDriver (`CodexCLIDriver`, `AgyCLIDriver`, `AgySubscriptionCLIDriver`, or `LocalHTTPDriver`)."""
    cfg = config.validated()
    if cfg.policy_kind == "kimi_cli":
        from .kimi_driver import Driver
        return Driver(cfg, run_dir, db)
    if cfg.policy_kind == "codex_cli":
        assert cfg.model in ALLOWED_CLI_MODELS
        return CodexCLIDriver(cfg, run_dir, db)
    if cfg.policy_kind == "agy_cli":
        if cfg.agy_auth == "subscription":
            assert cfg.model in ALLOWED_AGY_SUBSCRIPTION_MODELS
            return AgySubscriptionCLIDriver(cfg, run_dir, db)
        assert cfg.model in ALLOWED_AGY_MODELS
        return AgyCLIDriver(cfg, run_dir, db)
    if cfg.policy_kind == "local_http":
        return LocalHTTPDriver(cfg, run_dir, db)
    raise ValueError(f"Unsupported policy_kind={cfg.policy_kind!r}")

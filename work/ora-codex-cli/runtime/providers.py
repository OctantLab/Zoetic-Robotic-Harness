"""Explicit, auditable model transports. No scene reads, tools, or code execution.

Callers supply already-approved observations. This module does NOT make an
arbitrary host process safe: run it behind the isolated sensor/input gateway.
Native agent CLIs are intentionally disabled until complete egress interception
is implemented; a CLI's JSON event log is not its complete model input.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
from typing import Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class ProviderError(RuntimeError):
    pass


class CapabilityError(ProviderError):
    pass


class NativeAuditUnavailable(ProviderError):
    pass


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class ImageInput:
    mime_type: str
    data: bytes
    label: str = "camera"

    def content(self) -> list[dict]:
        if self.mime_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise CapabilityError("Only PNG, JPEG and WebP image inputs are supported")
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError("An image must contain exact non-empty bytes")
        return [{"type": "text", "text": self.label},
                {"type": "image_url", "image_url": {"url":
                 f"data:{self.mime_type};base64,{base64.b64encode(self.data).decode('ascii')}"}}]


@dataclass(frozen=True)
class ProviderConfig:
    provider: str
    model: str
    base_url: str
    api_key_env: str
    image_input: bool = False
    capability_evidence: str = ""
    timeout_seconds: float = 120.0
    max_response_bytes: int = 16 * 1024 * 1024
    # Only trusted operator configuration may set these. Never model-generated.
    parameters: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Mapping) -> "ProviderConfig":
        caps = value.get("capabilities", {})
        return cls(provider=value["provider"], model=value["model"],
                   base_url=value["base_url"],
                   api_key_env=value.get("api_key_env", {
                       "kimi": "MOONSHOT_API_KEY", "deepseek": "DEEPSEEK_API_KEY",
                       "qwen": "DASHSCOPE_API_KEY"}.get(value["provider"], "")),
                   image_input=caps.get("image_input", False),
                   capability_evidence=caps.get("evidence", ""),
                   timeout_seconds=value.get("timeout_seconds", 120.0),
                   max_response_bytes=value.get("max_response_bytes", 16 * 1024 * 1024),
                   parameters=dict(value.get("parameters", {})))

    def validate(self) -> None:
        if self.provider not in {"kimi", "deepseek", "qwen", "openai_compatible"}:
            raise ProviderError("Select kimi, deepseek, qwen, or openai_compatible explicitly")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ProviderError("An explicit model ID is required; no default model is selected")
        url = urlsplit(self.base_url)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ProviderError("base_url must be an explicit HTTPS URL without credentials/query/fragment")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env or ""):
            raise ProviderError("api_key_env must name one environment variable")
        if type(self.image_input) is not bool:
            raise CapabilityError("image_input must be a boolean")
        if self.image_input and not self.capability_evidence.strip():
            raise CapabilityError("Document model-specific image support in capabilities.evidence")
        if not 0 < self.timeout_seconds <= 600 or not 0 < self.max_response_bytes <= 64 * 1024 * 1024:
            raise ProviderError("Invalid transport timeout or response limit")
        # Forbid tools/remote resources and opaque server-side context. The model
        # may produce arbitrary code; our caller executes it in its own sandbox.
        supported = {"temperature", "top_p", "max_tokens", "max_completion_tokens",
                     "reasoning_effort", "thinking", "enable_thinking", "response_format"}
        if set(self.parameters) - supported:
            raise ProviderError("Unsupported parameters could introduce hidden inputs or tools")


@dataclass(frozen=True)
class ModelResult:
    provider: str
    model: str
    output: dict
    text: str
    raw_response: bytes
    message: dict

    def as_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model, "output": self.output,
                "text": self.text, "message": self.message,
                "raw_response": self.raw_response.decode("utf-8")}


def parse_output(text: str) -> dict:
    """Expose returned code, but never execute it or silently repair invalid JSON."""
    candidate = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n```", candidate)
    if fenced:
        candidate = fenced.group(1)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        code = re.fullmatch(r"```python\s*\n([\s\S]*?)\n```", text.strip())
        if code:
            return {"kind": "program", "language": "python", "code": code.group(1)}
        return {"kind": "text", "text": text}
    if not isinstance(value, dict):
        raise ProviderError("Structured model output must be a JSON object")
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Do not send observation data or Authorization to a redirected host.
        return None


class OpenAICompatibleProvider:
    """One explicit Chat Completions request per call; no automatic retries.

    All history and tool results, if used, must be included in approved message
    text by the caller. No provider-hosted tools or previous-session references.
    Authentication is transport metadata and never part of the model payload.
    """
    def __init__(self, config: ProviderConfig, audit,
                 transport: Callable[[bytes], bytes] | None = None):
        config.validate()
        self.config = config
        self.audit = audit
        self._injected_transport = transport
        self._http_status = 200

    def status(self) -> dict:
        return {"provider": self.config.provider, "model": self.config.model,
                "transport": "openai_compatible_chat_completions", "audit_ready": True,
                "account_access_verified": False, "model_capabilities_verified_live": False,
                "configured_image_input": self.config.image_input,
                "capability_evidence": self.config.capability_evidence,
                "endpoint": self.config.base_url.rstrip("/") + "/chat/completions"}

    def _transport(self, body: bytes) -> bytes:
        # Read only the specifically configured credential, at send time. Do not
        # log credentials, inherited environment, or exception strings/headers.
        key = os.environ.get(self.config.api_key_env)
        if not key:
            raise ProviderError(f"Missing credential environment variable: {self.config.api_key_env}")
        endpoint = self.config.base_url.rstrip("/") + "/chat/completions"
        try:
            req = Request(endpoint, data=body, method="POST", headers={
                "Content-Type": "application/json", "Accept": "application/json",
                "Authorization": "Bearer " + key})
            opener = build_opener(ProxyHandler({}), _NoRedirect())
            response = opener.open(req, timeout=self.config.timeout_seconds)
        except HTTPError as exc:
            response = exc  # Capture exact error body in the same audit trail.
        except (URLError, TimeoutError, OSError, ValueError):
            raise ProviderError("Provider transport failed; delivery is unknown") from None
        with response:
            self._http_status = response.code
            value = response.read(self.config.max_response_bytes + 1)
        if len(value) > self.config.max_response_bytes:
            # Preserve the bytes received, even if the response exceeds the cap.
            self.audit.record("response_prefix", value, {"provider": self.config.provider,
                              "model": self.config.model, "truncated": True})
            raise ProviderError("Provider response exceeded the configured limit")
        return value

    def complete(self, messages: Sequence[dict], *, episode_id: str,
                 operation: str = "decision") -> ModelResult:
        if not episode_id or not messages:
            raise ValueError("episode_id and approved messages are required")
        for message in messages:
            self._validate_message(message)
        body = canonical({"model": self.config.model, "messages": list(messages),
                          "stream": False, **self.config.parameters})
        if len(body) > 64 * 1024 * 1024:
            raise ProviderError("Request exceeds 64 MiB; reduce approved image payloads")
        self._http_status = 200
        self.audit.record("provider_route", canonical({
            "endpoint": self.config.base_url.rstrip("/") + "/chat/completions",
            "transport": "openai_compatible", "automatic_retries": False,
            "capability_evidence": self.config.capability_evidence}),
            {"provider": self.config.provider, "model": self.config.model,
             "operation": operation, "episode_id": episode_id})
        response = self.audit.exchange(body, self._injected_transport or self._transport,
                                       provider=self.config.provider, model=self.config.model,
                                       operation=operation, episode_id=episode_id)
        self.audit.record("provider_http_status", canonical({"status": self._http_status}),
                          {"provider": self.config.provider, "model": self.config.model,
                           "operation": operation, "episode_id": episode_id})
        if not 200 <= self._http_status < 300:
            raise ProviderError(f"Provider returned HTTP {self._http_status}; body retained in audit")
        try:
            parsed = json.loads(response)
            choice = parsed["choices"][0]
            message = choice["message"]
            text = message["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise ProviderError("Malformed provider response; exact response retained in audit") from None
        if choice.get("finish_reason") not in {None, "stop"}:
            raise ProviderError("Provider did not finish normally; output is not executable")
        if message.get("tool_calls"):
            raise ProviderError("Unexpected provider tool calls; tools must use the audited local runtime")
        if not isinstance(text, str):
            raise ProviderError("Expected textual JSON or Python code in model response")
        return ModelResult(self.config.provider, self.config.model,
                           parse_output(text), text, response, message)

    def generate(self, system: str, prompt: str, *, images: Sequence[ImageInput] = (),
                 episode_id: str, context: dict | None = None) -> ModelResult:
        content = [{"type": "text", "text": prompt}]
        if context is not None:
            content.append({"type": "text", "text": canonical(context).decode("utf-8")})
        for image in images:
            content.extend(image.content())
        return self.complete([{"role": "system", "content": system},
                              {"role": "user", "content": content}], episode_id=episode_id)

    def _validate_message(self, message: dict) -> None:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ProviderError("Messages may contain only role and approved content")
        if message["role"] not in {"system", "user", "assistant"}:
            raise ProviderError("Unsupported role")
        content = message["content"]
        if isinstance(content, str):
            return
        if not isinstance(content, list) or not content:
            raise ProviderError("Content must be non-empty text or approved image/text parts")
        for part in content:
            if (isinstance(part, dict) and set(part) == {"type", "text"}
                    and part["type"] == "text" and isinstance(part["text"], str)):
                continue
            if not self.config.image_input:
                raise CapabilityError("Selected model has no explicitly configured image capability")
            if (not isinstance(part, dict) or set(part) != {"type", "image_url"}
                    or part["type"] != "image_url" or not isinstance(part["image_url"], dict)
                    or set(part["image_url"]) != {"url"}):
                raise ProviderError("Unsupported content part")
            url = part["image_url"]["url"]
            if not isinstance(url, str) or not re.fullmatch(
                    r"data:image/(?:png|jpeg|webp);base64,[A-Za-z0-9+/]+={0,2}", url):
                raise ProviderError("Images must be captured inline data URLs, never remote references")
            try:
                base64.b64decode(url.split(",", 1)[1], validate=True)
            except ValueError:
                raise ProviderError("Invalid image encoding") from None


class NativeCLIAdapter:
    """Inspectable integration scaffold, NOT an enabled native execution path."""
    def __init__(self, provider: str, model: str, binary: str | None = None):
        if provider not in {"codex", "claude"}:
            raise ProviderError("Native provider must be codex or claude")
        if not model or (provider == "codex" and model not in {"gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.2-astra"}):
            raise ProviderError("Use the explicitly requested native model")
        self.provider, self.model = provider, model
        self.binary = binary or provider

    def status(self) -> dict:
        return {"provider": self.provider, "model": self.model,
                "transport": "native_direct_cli_disabled",
                "binary_available": shutil.which(self.binary) is not None,
                "audit_ready": False, "enabled": False,
                "reason": "Complete native CLI model requests and hidden tool context are not intercepted; JSON stdout is insufficient",
                "separate_audited_route": "native_codex.NativeCodexClient via controller_launch.py" if self.provider == "codex" else None,
                "account_access_verified": False}

    def build_command(self, workspace: str | Path, *, images: Sequence[str] = ()) -> list[str]:
        """For inspection only. A shell-escaped command is deliberately not built."""
        if self.provider == "codex":
            command = [self.binary, "exec", "--model", self.model, "--json",
                       "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
                       "--ignore-user-config", "--ignore-rules", "--cd", str(workspace)]
            for image in images:
                command += ["--image", str(image)]
            return command + ["-"]
        if images:
            raise CapabilityError("Claude native image input is not integrated; no unverified flags are emitted")
        return [self.binary, "--print", "--model", self.model, "--output-format", "json"]

    def run(self, *args, **kwargs):
        raise NativeAuditUnavailable(self.status()["reason"])

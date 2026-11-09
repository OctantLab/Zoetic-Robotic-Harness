#!/usr/bin/env python3
"""API-backed CLI. Read only approved, self-contained JSON from stdin.

No scene/image path arguments: approved images are already inline data URLs.
Native Codex/Claude status is available but execution fails closed.
"""
import argparse
import json
from pathlib import Path
import sys

from providers import NativeCLIAdapter, OpenAICompatibleProvider, ProviderConfig, ProviderError


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True,
                        help="Trusted provider configuration; never contains API key values")
    parser.add_argument("--status", action="store_true", help="No network or credential access")
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--episode-id")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text())
        if config.get("provider") in {"codex", "claude"}:
            adapter = NativeCLIAdapter(config["provider"], config["model"], config.get("binary"))
            if args.status:
                print(json.dumps(adapter.status(), ensure_ascii=False))
                return 0
            adapter.run()  # Explicit, auditable refusal. No subprocess is started.
        if args.status:
            adapter = OpenAICompatibleProvider(ProviderConfig.from_dict(config), None)
            print(json.dumps(adapter.status(), ensure_ascii=False))
            return 0
        if args.audit_dir is None or not args.episode_id:
            parser.error("--audit-dir and --episode-id are required for an API request")
        from audit import AuditLog
        audit = AuditLog(args.audit_dir)
        # Payloads are selected by the upstream approved-observation gateway.
        raw = sys.stdin.buffer.read(64 * 1024 * 1024 + 1)
        if len(raw) > 64 * 1024 * 1024:
            raise ValueError("CLI input exceeds 64 MiB")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or set(payload) != {"messages"}:
            raise ValueError("CLI input must contain exactly a messages array")
        adapter = OpenAICompatibleProvider(ProviderConfig.from_dict(config), audit)
        result = adapter.complete(payload["messages"], episode_id=args.episode_id)
        print(json.dumps(result.as_dict(), ensure_ascii=False))
        return 0
    except (ProviderError, ValueError, KeyError, OSError) as exc:
        # Provider exceptions never contain response bodies or Authorization.
        # Do not print arbitrary exceptions from transports or audit files.
        message = str(exc) if isinstance(exc, ProviderError) else type(exc).__name__
        print(json.dumps({"error": type(exc).__name__, "message": message}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

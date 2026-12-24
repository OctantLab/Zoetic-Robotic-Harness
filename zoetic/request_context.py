"""M02/M04 Responses history policy and M13 per-request accounting."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import re
import time

HISTORY_LIMIT = 8192
CAMERAS = {"head", "left_wrist", "right_wrist"}


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def hold_path(root: Path) -> Path:
    return root / "work/zrh-minimax-subscription/hold-2056.json"


def quota_blocked(cfg, root):
    return (getattr(cfg, "model", None) == "MiniMax-M4"
            and cfg.mode in ("formal", "smoke", "qualification")
            and hold_path(root).exists())


def quota_gate(db, *, latch=False):
    from .storage import write_json_atomic

    path = getattr(db, "path", None)
    if not path:
        return latch
    path = Path(path).resolve()
    root = getattr(db, "quota_root", path.parent)
    hold = hold_path(root)
    if latch:
        write_json_atomic(hold, {"code": 2056, "at": time.time(), "run": path.parent.name})
    return hold.exists()


def limited(payload):
    """Only provider errors count. Never match assistant or tool output."""
    if not isinstance(payload, dict):
        return False
    err = payload.get("error")
    if not err and payload.get("type") == "response.failed":
        response = payload.get("response")
        err = response.get("error") if isinstance(response, dict) else None
    if not err and payload.get("type") == "error":
        err = payload
    if not isinstance(err, dict):
        return False
    message = str(err.get("message", "")).lower()
    return str(err.get("code")) == "2056" or ("(2056)" in message and "usage limit" in message)


def content(item):
    parts = item.get("content")
    return parts if isinstance(parts, list) and all(isinstance(x, dict) for x in parts) else []


def image_hash(part):
    url = part.get("image_url")
    if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
        return digest(base64.b64decode(url.split(",", 1)[1], validate=True))
    return None


def compact_event(items):
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") in ("compaction", "context_compaction"):
            return "compact_item"
        if item.get("role") == "user":
            for part in content(item):
                text = str(part.get("text", ""))
                if text.startswith("The conversation history before this point"):
                    return "summary"
                if text.startswith("CRITICAL: Respond with TEXT ONLY.") and "summar" in text.lower():
                    return "summary_request"
    return None


class CameraHistory:
    """One driver, one run. Only known, published camera triples are removable."""

    def __init__(self, public: Path):
        self.public = public.resolve()
        self.known = {}
        self.hash_cache = {}
        self.current = None

    def register(self, paths):
        self.current = None
        if len(paths) != 3:
            return
        root = self.public / "observations"
        paths = [Path(p).resolve() for p in paths]
        obs = paths[0].parent.parent
        if (obs.parent != root or not re.fullmatch(r"obs-\d+", obs.name)
                or {p.parent.name for p in paths} != CAMERAS
                or any(p.name != "rgb.jpg" or p.parent.parent != obs for p in paths)):
            return
        packet = tuple(sorted((digest(p.read_bytes()), "/public/" + p.relative_to(self.public).as_posix())
                              for p in paths))
        self.current = obs.name, packet
        self.known[self.current] = paths

    def _hash(self, part):
        url = part.get("image_url")
        if not isinstance(url, str):
            return None
        key = digest(url.encode())
        if key not in self.hash_cache:
            self.hash_cache[key] = image_hash(part)
        return self.hash_cache[key]

    def identify(self, item):
        parts = content(item)
        images = [p for p in parts if p.get("type") == "input_image"]
        if len(images) != 3:
            return None
        hashes = [self._hash(p) for p in images]
        if None in hashes:
            return None
        text = "\n".join(str(p.get("text", "")) for p in parts)
        ids = re.findall(r'"obs_id"\s*:\s*"(obs-\d+)"', text)
        matches = [k for k in self.known if [x[0] for x in k[1]] == sorted(hashes)]
        if len(matches) > 1:
            matches = [k for k in matches if k[0] in ids]
        return matches[0] if len(matches) == 1 else None

    def rewrite(self, raw, maximum, *, compact=False):
        from .storage import write_atomic

        if not self.current or compact:
            return raw
        try:
            payload = json.loads(raw)
            items = payload.get("input")
            if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
                return raw
            groups = [(i, self.identify(x)) for i, x in enumerate(items)
                      if x.get("role") == "user" and any(p.get("type") == "input_image" for p in content(x))]
            event = compact_event(items)
            if event == "summary_request":
                return raw
            if not groups and event in ("summary", "compact_item"):
                # After a CLI summary the active camera attachment may be absent.
                # Restore it at a stable user boundary, never on the compact endpoint.
                user = next((x for x in items if x.get("role") == "user" and content(x)), None)
                if user is None:
                    return raw
                parts = []
                for path in self.known[self.current]:
                    data = path.read_bytes()
                    if (digest(data), "/public/" + path.relative_to(self.public).as_posix()) not in self.current[1]:
                        return raw
                    parts.append({"type": "input_image", "image_url":
                                  "data:image/jpeg;base64," + base64.b64encode(data).decode()})
                user["content"].extend(parts)
            elif groups and groups[-1][1] == self.current:
                # Keep the first copy of the trailing identical observations for prefix caching.
                keep = boundary = groups[-1][0]
                for pos, key in reversed(groups[:-1]):
                    if key != self.current:
                        break
                    keep = pos
                changed = False
                for pos, key in groups:
                    if pos == keep or key is None or not all(p.is_file() for p in self.known[key]):
                        continue
                    item = items[pos]
                    refs = dict(key[1])
                    if len(refs) != 3:
                        refs = None
                    for part in content(item):
                        if part.get("type") == "input_image":
                            ref = refs[self._hash(part)] if refs else "/public/observations/" + key[0] + "/packet.json"
                            part.clear()
                            part.update(type="input_text", text=ref)
                            changed = True
                # Only archive completed earlier turns. Keep all active tool feedback intact.
                for item in items[:boundary]:
                    if item.get("type") != "function_call_output":
                        continue
                    out = item.get("output")
                    if not isinstance(out, (str, list)):
                        continue
                    blob = encode(out)
                    if len(blob) <= HISTORY_LIMIT:
                        continue
                    sha = digest(blob)
                    target = self.public / "history" / (sha + ".json")
                    if not target.exists() or digest(target.read_bytes()) != sha:
                        write_atomic(target, blob)
                    item["output"] = encode({"path": "/public/history/" + target.name,
                                             "sha256": sha, "bytes": len(blob)}).decode()
                    changed = True
                if not changed:
                    return raw
            else:
                return raw
            result = encode(payload)
            return result if len(result) <= maximum else raw
        except (ValueError, UnicodeError, OverflowError, OSError):
            return raw


def image_count(node):
    if isinstance(node, dict):
        if node.get("type") in ("input_image", "image", "image_url") or "inlineData" in node:
            return 1
        return sum(image_count(x) for x in node.values())
    if isinstance(node, list):
        return sum(image_count(x) for x in node)
    return 0


def audit(raw, original, usage, previous, compact, attempted):
    """Measure exact repeated input items by bytes; this is not provider cache attribution."""
    inp, hit = usage.get("input_tokens"), usage.get("cached_tokens")
    misses = inp - hit if isinstance(inp, int) and isinstance(hit, int) and 0 <= hit <= inp else None
    stats = dict(attempted=attempted, input_tokens=inp, cached_tokens=hit, uncached_tokens=misses,
                 original_bytes=len(original), request_bytes=len(raw), original_sha256=digest(original),
                 images_before=None, images=None, repeat_ratio=None, compact="endpoint" if compact else None)
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return stats
        items = payload.get("input", payload.get("messages", payload.get("contents")))
        if not isinstance(items, list):
            return stats
        stats["images"] = image_count(items)
        stats["images_before"] = image_count(json.loads(original).get("input")) if original != raw else stats["images"]
        stats["compact"] = stats["compact"] or compact_event(items)
        sizes = [encode(item) for item in items]
        keys = [digest(x) for x in sizes]
        total = sum(map(len, sizes))
        if total and attempted:
            stats["repeat_ratio"] = sum(len(b) for k, b in zip(keys, sizes) if k in previous) / total
            previous.update(keys)
    except (ValueError, UnicodeError, OverflowError, RecursionError):
        pass
    return stats

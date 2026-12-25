"""Audited client for a local OpenAI-compatible chat server (vLLM, llama.cpp server, ...).

- Loopback only: the endpoint host must be 127.0.0.1, localhost or ::1, and environment proxies are
  ignored, so observations never leave this machine.
- Every request is written to the run's audit directory before it is sent; if that write fails the
  request is not sent. Images are recorded by public path and hash (the files stay in the run).
- Token counts come from the server's `usage`; when the server does not report them they are recorded
  as null (unknown), never as 0.
- No hard timeout on a model call. A server that is not reachable is retried and the wait is credited
  as a host wait, like provider back-off for the CLI policies.
"""
import base64
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request

LOOPBACK = ('127.0.0.1', 'localhost', '::1')
CONNECT_RETRIES = (5, 10, 20, 30, 60, 60)


class LocalChat:
    def __init__(self, profile, run, public):
        host = urllib.parse.urlparse(profile['endpoint']).hostname
        if host not in LOOPBACK: raise ValueError(f'policy endpoint must be on this machine (loopback), got {host!r}')
        self.p = profile; self.public = public; self.count = 0
        self.audit = run/'local-policy/model-calls'; self.audit.mkdir(parents=True, exist_ok=True)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(self, path, body):
        request = urllib.request.Request(self.p['endpoint'].rstrip('/') + path, data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        with self.opener.open(request, timeout=None) as response:
            return json.loads(response.read())

    def chat(self, system, text, images, schema=None, credit=None):
        """images: list of (label, public path like /observations/<id>/head/rgb.jpg)."""
        self.count += 1; tag = f'{self.count:04d}'
        files = [(label, path, (self.public/path.lstrip('/')).read_bytes()) for label, path in images]
        record = {'model': self.p['served_model'], 'system_sha256': hashlib.sha256(system.encode()).hexdigest(), 'text': text,
                  'images': [{'label': label, 'path': path, 'sha256': hashlib.sha256(data).hexdigest()} for label, path, data in files],
                  'sampling': {k: self.p[k] for k in ('temperature', 'max_tokens') if k in self.p}, 'created': time.time()}
        (self.audit/f'{tag}-request.json').write_text(json.dumps(record, ensure_ascii=False, indent=1))   # before sending
        if not (self.audit/'system.txt').exists(): (self.audit/'system.txt').write_text(system)
        content = [{'type': 'text', 'text': text}]
        for label, path, data in files:
            mime = 'image/jpeg' if path.endswith('.jpg') else 'image/png'
            content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,' + base64.b64encode(data).decode()}})
        body = {'model': self.p['served_model'], 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}],
                'temperature': self.p.get('temperature', 0.2), 'max_tokens': self.p.get('max_tokens', 600), **self.p.get('extra_body', {})}
        if schema is not None:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'step', 'schema': schema, 'strict': True}}
        started = time.time(); attempt = 0
        while True:
            try:
                reply = self.post('/chat/completions', body); break
            except urllib.error.URLError as exc:
                if isinstance(exc, urllib.error.HTTPError) or attempt >= len(CONNECT_RETRIES): raise
                wait = CONNECT_RETRIES[attempt]; attempt += 1
                if credit: credit(time.time() - started + wait, 'local_policy_server_unreachable')
                time.sleep(wait); started = time.time()
        latency = time.time() - started
        choice = (reply.get('choices') or [{}])[0]; usage = reply.get('usage') or {}
        out = {'text': (choice.get('message') or {}).get('content') or '', 'finish_reason': choice.get('finish_reason'),
               'input_tokens': usage.get('prompt_tokens'), 'output_tokens': usage.get('completion_tokens'),
               'latency_s': round(latency, 3), 'tag': tag}
        (self.audit/f'{tag}-response.json').write_text(json.dumps({**out, 'raw_usage': usage or None, 'server_model': reply.get('model')},
                                                                  ensure_ascii=False, indent=1))
        return out

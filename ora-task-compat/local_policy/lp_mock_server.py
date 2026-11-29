"""Scripted stand-in for a local OpenAI-compatible chat server (tests and no-GPU rehearsals; not a model).

`serve(responder)` starts it on a free loopback port. `responder(body) -> str | dict` gets the decoded
request body and returns the assistant text (or a dict with `text` and optional `usage`).
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Mock:
    def __init__(self, responder, model='mock-model', report_usage=True):
        self.responder, self.model, self.report_usage, self.requests = responder, model, report_usage, []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def reply(self, payload):
                data = json.dumps(payload).encode()
                self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(data)))
                self.end_headers(); self.wfile.write(data)
            def do_GET(self):
                self.reply({'data': [{'id': mock.model}]})
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                mock.requests.append(body)
                answer = mock.responder(body)
                if isinstance(answer, str): answer = {'text': answer}
                payload = {'model': mock.model, 'choices': [{'message': {'role': 'assistant', 'content': answer['text']}, 'finish_reason': 'stop'}]}
                if mock.report_usage: payload['usage'] = answer.get('usage', {'prompt_tokens': 1000, 'completion_tokens': 80})
                self.reply(payload)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.endpoint = f'http://127.0.0.1:{self.server.server_address[1]}/v1'
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown(); self.server.server_close()


def scripted(replies):
    """Responder that returns the given replies in order (dicts are JSON-encoded)."""
    queue = list(replies)
    def responder(body):
        if not queue: raise RuntimeError('mock server script exhausted')
        item = queue.pop(0)
        return item if isinstance(item, str) else json.dumps(item)
    responder.remaining = queue
    return responder


def serve(responder, **kwargs):
    return Mock(responder, **kwargs)

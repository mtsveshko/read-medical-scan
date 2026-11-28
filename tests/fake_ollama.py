"""A stand-in for a local Ollama server, so the tests need no GPU and no model.

It answers the three endpoints the scripts use and records every request body,
so a test can assert on what was actually sent over the wire.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

MODELS = {
    "fake-vision:1": ["completion", "vision"],
    "fake-text:1": ["completion"],
    "fake-vision:1-cloud": ["completion", "vision"],     # proxied to a remote service
}


class FakeOllama:
    def __init__(self):
        self.answers = []            # consumed in order; the last one repeats
        self.prompt_tokens = 5000
        self.raw_reply = None        # bytes to send instead of JSON on /api/generate
        self.requests = []           # (path, parsed body)
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send(200, {"models": [{"name": n} for n in MODELS]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                fake.requests.append((self.path, body))
                if self.path == "/api/show":
                    caps = MODELS.get(body.get("model"))
                    if caps is None:
                        self._send(404, {"error": "model '%s' not found" % body.get("model")})
                    else:
                        self._send(200, {"capabilities": caps})
                elif self.path == "/api/generate" and fake.raw_reply is not None:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(fake.raw_reply)))
                    self.end_headers()
                    self.wfile.write(fake.raw_reply)
                elif self.path == "/api/generate":
                    answer = fake.answers.pop(0) if len(fake.answers) > 1 else (
                        fake.answers[0] if fake.answers else "nothing to say")
                    self._send(200, {"response": answer, "prompt_eval_count": fake.prompt_tokens,
                                     "eval_count": 12})
                else:
                    self._send(404, {"error": "not found"})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def generate_calls(self):
        return [body for path, body in self.requests if path == "/api/generate"]

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def fake_ollama():
    server = FakeOllama()
    try:
        yield server
    finally:
        server.stop()
        assert not server.thread.is_alive(), "fake Ollama server thread is still running"

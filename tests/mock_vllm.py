"""A stand-in for `vllm serve` in local tests: an OpenAI-compatible HTTP server with deterministic replies.

Every request is appended to a JSON-lines log (model, messages or prompt, sampling parameters, max_tokens), so a
test can check byte for byte what a reading loop sent. Replies depend only on the request:
  - memory update (user message ends with "Updated memory...:"): "Notes <h>: " + the first words of the section;
    with MOCK_TRUNC_EVERY=k every k-th distinct section gets a reply of exactly max_tokens words (finish_reason
    "length"), with MOCK_TAG_EVERY=k every k-th one contains a "<memory_2>" tag;
  - final answer (ends with "Your answer:"): "Therefore, the answer is " + the first word of the memory;
  - /v1/completions (the fixed-prompt probe): a fixed text and log-probabilities derived from the prompt.
Token counts are whitespace words. GET /v1/models lists the served model name.

Usage: python mock_vllm.py --port 8000 --served-model-name NAME --log requests.jsonl [--pid-file F]
"""
import argparse
import hashlib
import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()


def h(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def reply(content, max_tokens):
    if content.rstrip().endswith("Your answer:"):
        m = re.findall(r"Notes \d+: (\S+)", content)
        return f"Therefore, the answer is {m[-1] if m else 'unknown'}.", "stop"
    sec = content.split("<section>\n", 1)[-1].split("\n</section>", 1)[0]
    part = re.search(r"update memory part (\d+)", content)
    head = part.group(1) if part else "1"
    words = sec.split()
    k = h(sec)
    trunc, tag = int(os.environ.get("MOCK_TRUNC_EVERY", "0")), int(os.environ.get("MOCK_TAG_EVERY", "0"))
    if trunc and k % trunc == 0:
        return " ".join((words * (max_tokens // max(len(words), 1) + 1))[:max_tokens]), "length"
    text = f"Notes {head}: " + " ".join(words[:12])
    if tag and k % tag == 0:
        text += " <memory_2> copied </memory_2>"
    return text, "stop"


class Handler(BaseHTTPRequestHandler):
    served = "mock"
    log_path = None

    def log_message(self, *args):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == "/v1/models":
            self._send({"object": "list", "data": [{"id": self.served, "object": "model"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        with LOCK, open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(path=self.path, **req), ensure_ascii=False) + "\n")
        if req.get("model") != self.served:
            self._send({"error": f"model {req.get('model')} not served"}, 404)
            return
        if self.path == "/v1/chat/completions":
            content = req["messages"][-1]["content"]
            text, fin = reply(content, req.get("max_tokens", 1024))
            ctok = min(len(text.split()), req.get("max_tokens", 1024))
            self._send({"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                     "finish_reason": fin}],
                        "usage": {"prompt_tokens": len(content.split()), "completion_tokens": ctok,
                                  "total_tokens": len(content.split()) + ctok}})
        elif self.path == "/v1/completions":
            k = h(req["prompt"])
            toks = [f"t{(k >> i) % 97}" for i in range(8)]
            self._send({"choices": [{"index": 0, "text": " ".join(toks),
                                     "logprobs": {"tokens": toks,
                                                  "token_logprobs": [-((k >> i) % 13) / 10 for i in range(8)],
                                                  "top_logprobs": [{t: -0.1, "x": -2.0} for t in toks]}}]})
        else:
            self._send({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--pid-file", default=None)
    a = ap.parse_args()
    Handler.served, Handler.log_path = a.served_model_name, a.log
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    srv.daemon_threads = True
    if a.pid_file:
        with open(a.pid_file, "w") as f:
            f.write(str(os.getpid()))
    srv.serve_forever()


if __name__ == "__main__":
    main()

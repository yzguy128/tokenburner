"""A stand-in for an engine: answers chats at once and tells speeds that depend on its settings. For tests only."""
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(sys.argv[1])
MODE = os.environ.get("FAKE_MODE", "gain")
LOAD = float(os.environ.get("FAKE_LOAD", "0"))
READ, WRITE = 5000.0, 200.0
if MODE != "flat":
    READ *= {"2": 1.2, "0": .8}.get(os.environ.get("PYROCLAST_BESIDE"), 1)
    WRITE *= {"1": 1.1, "0": .7}.get(os.environ.get("PYROCLAST_READ_AHEAD"), 1)
if os.environ.get("PYROCLAST_EXPERT_TAILS") == "0":
    print("out of memory", flush=True)
    raise SystemExit(1)
STEPS = """{} of {} tokens rank 0: GPU 10.00 ms from first to last stamp, host 14.00 ms
  experts in VRAM                                 6.000 ms  60.0 %
  partial sums, wait                              4.000 ms  40.0 %
{} of {} tokens rank 1: GPU 10.00 ms from first to last stamp, host 10.50 ms
  experts in VRAM                                 9.000 ms  90.0 %
  partial sums, wait                              1.000 ms  10.0 %
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        data = {"/stats": {"slots": 1, "active": 0, "agents": []}, "/v1/models": {"data": [{"id": "fake"}]}}.get(self.path)
        self.send_response(200 if data else 404)
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_POST(self):
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = asked["messages"][0]["content"]
        text, tokens = "fine", len(prompt) // 4
        if "17 + 25" in prompt:
            text = "42"
        elif "being tuned right now" in prompt:
            if path := os.environ.get("FAKE_ASKED"):
                with open(path, "a") as out:
                    out.write(prompt + "\n=====\n")
            wanted = re.search(r"^- (PYROCLAST_(?:READ_AHEAD=1|BESIDE=2))", prompt.split("Settings that can")[1], re.M)
            text = f"This looks promising.\nNEXT: {wanted[1] if wanted else 'rm -rf /'}"
        if "PYROCLAST_STAMPS" in os.environ:
            print(STEPS.format("chunk", tokens, "chunk", tokens) + STEPS.format("decode", 1, "decode", 1), end="", flush=True)
        time.sleep(float(os.environ.get("FAKE_PACE", "0")))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        timings = {"prompt_n": tokens, "prompt_per_second": READ, "predicted_n": 100, "predicted_per_second": WRITE}
        for part in ({"choices": [{"delta": {"content": text}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": timings}):
            self.wfile.write(b"data: " + json.dumps(part).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


time.sleep(LOAD)
print("ready after 0.1 s: two ranks on devices 0 and 1, 90 of 100 target experts in VRAM", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()

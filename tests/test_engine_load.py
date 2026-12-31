import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_load as el  # noqa: E402

STATS = {"slots": 4, "active": 3, "agents": [{"state": "writing"}, {"state": "reading"}, {"state": "idle"}], "tokens_total": 7, "now": 1}
SLOTS = [{"id": 0, "is_processing": True, "id_task": 5, "next_token": [{"n_decoded": 3}]}, {"id": 1, "is_processing": False}]
VLLM = """# HELP vllm:num_requests_running Number
vllm:num_requests_running{engine="0",model_name="a b"} 2.0
vllm:num_requests_waiting{engine="0",model_name="a b"} 1.0
vllm:num_requests_waiting_by_reason{reason="x"} 9.0
vllm:generation_tokens_total{engine="0"} 1.5e+03
"""


class LoadTests(unittest.TestCase):
    def serve(self, pages):
        asked = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.path)
                text = pages.get(self.path)
                self.send_response(200 if text is not None else 404)
                self.end_headers()
                self.wfile.write((text or "").encode())

            def log_message(self, *_):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port, asked

    def test_what_engines_tell(self):
        for pages, told in (({"/stats": json.dumps(STATS)}, (4, 2, 1)), ({"/slots": json.dumps(SLOTS)}, (2, 1, 0)), ({"/metrics": VLLM}, (0, 2, 1)),
                            ({"/stats": "<html>", "/slots": json.dumps(SLOTS)}, (2, 1, 0))):
            found, _ = el.load(self.serve(pages)[0])
            self.assertEqual((found.slots, found.busy, found.waiting), told)
        for pages in ({}, {"/stats": "[]", "/slots": "[]", "/metrics": "go_threads 5"}, {"/stats": "{}", "/slots": '{"error": 1}'}):
            self.assertEqual(el.load(self.serve(pages)[0]), (None, None))
        self.assertEqual(el.load(1), (None, None))

    def test_load_accepts_the_engine_host(self):
        port, _ = self.serve({"/stats": json.dumps(STATS)})
        with patch.object(el.http.client, "HTTPConnection", wraps=el.http.client.HTTPConnection) as connection:
            found, _ = el.load(port, host="localhost")
        self.assertEqual(found.slots, 4)
        self.assertEqual(connection.call_args.args[0], "localhost")

    def test_only_the_page_that_answered_is_asked_again(self):
        port, asked = self.serve({"/slots": json.dumps(SLOTS)})
        watch = el.Watch(port)
        watch.look()
        watch.look()
        self.assertEqual(asked, ["/stats", "/slots", "/slots"])
        port, asked = self.serve({})
        watch = el.Watch(port)
        watch.look()
        watch.look()
        self.assertEqual(len(asked), 3)

    def test_idle_and_stuck(self):
        watch, idle, busy = el.Watch(1), el.Load(1, 0, 0, "a"), el.Load(1, 1, 0, "b")
        with patch.object(el.time, "monotonic") as clock:
            def at(now, load):
                clock.return_value = now
                watch.note(load, now)
                return watch.idle(), watch.stuck()
            self.assertEqual(at(100, idle), (0, 0))
            self.assertEqual(at(160, idle), (60, 0))
            self.assertEqual(at(170, el.Load(1, 0, 0, "c")), (0, 0))  # a chat came and went between two looks
            self.assertEqual(at(200, busy), (0, 0))
            self.assertEqual(at(500, busy), (0, 300))
            self.assertEqual(at(510, el.Load(1, 1, 0, "d")), (0, 0))
            self.assertEqual(at(600, idle), (0, 0))
            self.assertEqual(at(700, None), (0, 0))  # no answer
            self.assertEqual(at(710, idle), (0, 0))
            self.assertEqual(at(711, el.Load(1, 0, 1, "a")), (0, 0))


if __name__ == "__main__":
    unittest.main()

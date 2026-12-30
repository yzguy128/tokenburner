import socket
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_page as ep  # noqa: E402

PAGES = {"/": (200, "text/html; charset=utf-8"), "/json": (200, "application/json"), "/metrics": (200, "text/plain"),
         "/login": (401, "text/html"), "/loading": (503, "text/html"), "/moved": (302, "")}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status, kind = PAGES.get(self.path, (404, "text/html"))
        if "gzip" not in self.headers.get("Accept-Encoding", ""):
            kind = "text/plain"
        self.send_response(status)
        self.send_header("Content-Type", kind)
        if status == 302:
            self.send_header("Location", "/")
        self.end_headers()

    def log_message(self, *_):
        pass


class PageTests(unittest.TestCase):
    def test_addresses(self):
        for text, full in (("", ""), ("/metrics", "http://localhost:{port}/metrics"), ("localhost:3000", "http://localhost:3000"),
                           (" https://me.lan/d?a=b ", "https://me.lan/d?a=b"), ("localhost:{port}", "http://localhost:{port}")):
            self.assertEqual(ep.address(text), full)
        for text in ("file:///x", "javascript://x", "http://", "http://a:99999", "http://a b", "http://a/{x}"):
            with self.assertRaises(ValueError, msg=text):
                ep.address(text)

    def test_what_answers(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        root = f"http://localhost:{server.server_port}"
        with patch.dict("os.environ", {"http_proxy": "http://127.0.0.1:9"}):
            for path, website, named in (("/", True, True), ("/moved", True, True), ("/json", False, True), ("/metrics", False, True),
                                         ("/login", False, True), ("/loading", False, False), ("/none", False, False)):
                self.assertEqual((ep.answers(root + path, True), ep.answers(root + path)), (website, named), path)

    def test_no_web_server(self):
        with socket.create_server(("127.0.0.1", 0)) as quiet:
            port = quiet.getsockname()[1]

            def talk():
                link, _ = quiet.accept()
                link.recv(999)
                link.sendall(b"no HTTP here\\n")
                link.close()
            threading.Thread(target=talk, daemon=True).start()
            self.assertFalse(ep.answers(f"http://127.0.0.1:{port}/"))
        self.assertFalse(ep.answers(f"http://127.0.0.1:{port}/"))


if __name__ == "__main__":
    unittest.main()

import json
import sys
import tempfile
import threading
import unittest
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine_process  # noqa: E402
import engine_review as er  # noqa: E402
import engine_update as eu  # noqa: E402
from test_engine_update import sh  # noqa: E402


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dev, self.mine = self.root / "dev", self.root / "mine"
        self.dev.mkdir()
        sh(self.dev, "init", "-q", "-b", "main")
        (self.dev / "run.sh").write_text("example\n")
        self.publish("a\nb\nc\nd\ne\nf\ng\n", "First")
        sh(self.root, "clone", "-q", str(self.dev), str(self.mine))
        for name in ("user.name", "user.email"):
            sh(self.mine, "config", name, "me")
        self.source = replace(eu.watched("Mine", str(self.mine), "github.com/a/b"), url=str(self.dev))
        backups = patch.object(eu, "BACKUPS", self.root / "backups")
        backups.start()
        self.addCleanup(backups.stop)
        self.launcher = self.mine / "my launcher.sh"
        self.launcher.write_text("server --port 1 --api-key SECRET\n")

    def publish(self, text, message, name="code"):
        (self.dev / name).write_text(text)
        sh(self.dev, "add", "-A")
        sh(self.dev, "commit", "-q", "-m", message)

    def fetched(self):
        eu.fetch(self.source)
        return eu.new_commits(self.source)

    def state(self):
        return (sh(self.mine, "rev-parse", "HEAD"), sh(self.mine, "status", "--porcelain"), sh(self.mine, "branch", "--show-current"),
                {p.name: p.read_bytes() for p in self.mine.iterdir() if p.is_file()})

    def test_update_keeps_edits_commits_and_launchers(self):
        (self.mine / "own").write_text("mine\n")
        sh(self.mine, "add", "own")
        sh(self.mine, "commit", "-q", "-m", "My commit")
        (self.mine / "code").write_text("a\nb\nc\nd\ne\nf\nMY EDIT\n")
        (self.mine / "run.sh").write_text("my options\n")
        self.publish("NEW\nb\nc\nd\ne\nf\ng\n", "Second")
        (self.dev / "run.sh").unlink()
        self.publish("x", "Drop the example", "other")
        commits = self.fetched()
        # The update removes a script the user edited and starts engines with: that must not get lost.
        with self.assertRaisesRegex(RuntimeError, "conflict.*run.sh"):
            eu.update(self.source, commits[0].id, [self.launcher, self.mine / "run.sh"])
        self.assertEqual((self.mine / "run.sh").read_text(), "my options\n")
        keep, ref = eu.update(self.source, commits[1].id, [self.launcher, self.mine / "run.sh"])
        self.assertEqual((self.mine / "code").read_text(), "NEW\nb\nc\nd\ne\nf\nMY EDIT\n")
        self.assertEqual((self.mine / "own").read_text(), "mine\n")
        self.assertEqual((self.mine / "run.sh").read_text(), "my options\n")
        self.assertIn("SECRET", self.launcher.read_text())
        self.assertEqual(sorted(p.name for p in keep.iterdir()), ["1-my launcher.sh", "2-run.sh"])
        self.assertIn("MY EDIT", sh(self.mine, "show", f"{ref}:code"))
        self.assertEqual(sh(self.mine, "stash", "list"), "")

    def test_unedited_launcher_that_the_update_removes_is_restored(self):
        (self.dev / "run.sh").unlink()
        self.publish("x", "Drop the example", "other")
        eu.update(self.source, self.fetched()[0].id, [self.mine / "run.sh"])
        self.assertEqual((self.mine / "run.sh").read_text(), "example\n")

    def test_conflicts_put_everything_back(self):
        self.publish("THEIRS\nb\nc\nd\ne\nf\ng\n", "Second")
        commit = self.fetched()[0].id
        (self.mine / "staged").write_text("new\n")
        sh(self.mine, "add", "staged")
        (self.mine / "code").write_text("MINE\nb\nc\nd\ne\nf\ng\n")
        before = self.state()
        with self.assertRaisesRegex(RuntimeError, "conflict with the update in: code"):
            eu.update(self.source, commit, [self.launcher])
        self.assertEqual(self.state(), before)
        sh(self.mine, "commit", "-q", "-am", "My commit")  # the same as a commit
        before = self.state()
        with self.assertRaisesRegex(RuntimeError, "conflict with the update in: code"):
            eu.update(self.source, commit, [self.launcher])
        self.assertEqual(self.state(), before)

    def test_own_file_in_the_way_stops_the_update(self):
        self.publish("theirs", "Same name", self.launcher.name)
        (self.mine / ".git/info/exclude").write_text("*.sh\n")  # git overwrites ignored files without a word
        before = self.state()
        with self.assertRaisesRegex(RuntimeError, "my launcher.sh"):
            eu.update(self.source, self.fetched()[0].id, [])
        self.assertEqual(self.state(), before)

    def test_instructions(self):
        (self.mine / "code").write_text("a\nb\nc\nd\ne\nf\nMY EDIT\n")
        self.publish("NEW\nb\nc\nd\ne\nf\ng\n", "Second")
        commits = self.fetched()
        found = er.compare(self.source, commits[0].id)
        self.assertEqual((found["mine"], found["both"], found["untracked"]), (["code"], ["code"], ["my launcher.sh"]))
        self.assertIn("Also changed by the update: code", er.summary(found))
        given = commits, [str(self.launcher)], "/models", "make", self.mine
        text = er.for_model(self.source, commits, found, *given[1:])
        for part in (commits[0].id, str(self.mine), str(self.launcher), "/models", "+MY EDIT", "+NEW", "Never delete", "--api-key"):
            self.assertIn(part, text)
        agent = er.for_agent(self.source, *given)
        for part in (commits[0].id, str(self.launcher), "wait for my answer", "git clean"):
            self.assertIn(part, agent)
        self.assertNotIn("SECRET", text + agent)
        self.assertNotIn("MY EDIT", agent)
        found["my_diff"] = "x" * 10**6
        self.assertLess(len(er.for_model(self.source, commits, found, *given[1:], limit=8000)), 13000)

    def test_build_command(self):
        self.assertEqual(eu.build_command(self.mine), "")
        for name in ("build", "build-rocm"):
            (self.mine / name).mkdir()
            (self.mine / name / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={self.mine.resolve()}\n")
        self.assertRegex(eu.build_command(self.mine), r"^cmake --build build --config Release --parallel \d+$")
        self.launcher.write_text(f"{self.mine}/build-rocm/bin/server\n")
        self.assertIn("--build build-rocm ", eu.build_command(self.mine, [self.launcher]))

    def test_build_command_for_code_in_a_subfolder(self):
        def built(name, home):
            (self.mine / name).mkdir()
            (self.mine / name / "CMakeCache.txt").write_text(f"CMAKE_HOME_DIRECTORY:INTERNAL={home}\n")
        built("build-old", "/somewhere/else")
        built("build-other", f"{self.mine.resolve()}-2")
        self.assertEqual(eu.build_command(self.mine), "")
        built("build-a-part", self.mine.resolve() / "tools/vision")
        built("build-main", self.mine.resolve() / "engine")
        self.assertIn("--build build-main ", eu.build_command(self.mine))

    def test_programs_that_run_from_a_folder(self):
        import shutil
        import subprocess
        self.assertEqual(engine_process.using(self.mine), [])
        shutil.copy(shutil.which("sleep"), self.mine / "server")
        child = subprocess.Popen([self.mine / "server", "30"])
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        self.assertEqual(engine_process.using(self.mine), [f"server (PID {child.pid})"])


class ChatTests(unittest.TestCase):
    def serve(self, reply):
        test, self.asked = self, []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "qwen"}]}')

            def do_POST(self):
                test.asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                reply(self)

            def log_message(self, *_):
                pass
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return er.Chat(server.server_port)

    @staticmethod
    def say(handler, *parts, end="stop"):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for part in parts:
            handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": part}]}).encode() + b"\n\n")
            handler.wfile.flush()
        if end:
            handler.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": end}]}).encode() + b"\n\ndata: [DONE]\n\n")

    def test_streams_the_answer_without_thinking(self):
        chat, seen = self.serve(lambda h: self.say(h, {"reasoning_content": "hm"}, {"content": "<think>x"}, {"content": "</think>Pull "},
                                                   {"content": "only"})), []
        with patch.dict("os.environ", {"http_proxy": "http://127.0.0.1:9"}):
            self.assertEqual(chat.ask(["hello"], seen.append), "Pull only")
        self.assertEqual((seen[1], seen[-1], self.asked[0]["model"]), ("", "Pull only", "qwen"))

    def test_manual_endpoint_is_checked_and_used(self):
        local = self.serve(lambda h: self.say(h, {"content": "manual"}))
        chat = er.Chat(f"127.0.0.1:{local.port}")
        self.assertEqual(chat.check(), ("qwen",))
        self.assertEqual(chat.ask(["hello"], lambda _: None), "manual")
        self.assertEqual(chat.host, "127.0.0.1")

    def test_endpoint_parsing(self):
        for text, expected in ((" localhost:8080 ", er.Endpoint("localhost", 8080)),
                               ("127.0.0.1:1", er.Endpoint("127.0.0.1", 1)),
                               ("[::1]:65535", er.Endpoint("::1", 65535))):
            self.assertEqual(er.parse_endpoint(text), expected)
        self.assertEqual(str(er.Endpoint("::1", 8080)), "[::1]:8080")
        for text in ("", "localhost", "localhost:0", "localhost:65536", "localhost:http",
                     "http://localhost:8080", "localhost:8080/path", "local host:8080", "::1:8080"):
            with self.assertRaises(ValueError, msg=text):
                er.parse_endpoint(text)

    def test_shorter_question_when_the_first_is_too_long(self):
        chat = self.serve(lambda h: h.send_error(400) if len(self.asked) == 1 else self.say(h, {"content": "ok"}))
        self.assertEqual(chat.ask(["long", "short"], lambda _: None), "ok")
        self.assertEqual(self.asked[1]["messages"][0]["content"], "short")

    def test_question_waits_for_the_model_and_checks_the_answer(self):
        replies = [lambda h: h.send_error(503), lambda h: self.say(h, {"content": "17 + 25 = 42."}), lambda h: self.say(h, {"content": "142"})]
        port = self.serve(lambda h: replies.pop(0)(h)).port
        with patch.object(er.time, "sleep"):
            self.assertEqual(er.test_question(port), ("17 + 25 = 42.", True))
        self.assertEqual(er.test_question(port), ("142", False))

    def test_problems_are_told(self):
        for reply, words in ((lambda h: h.send_error(401), "API key"), (lambda h: h.send_error(404), "OpenAI"),
                             (lambda h: self.say(h, {"content": "half"}, end=""), "broke off"), (lambda h: self.say(h), "no answer")):
            with self.assertRaisesRegex(RuntimeError, words):
                self.serve(reply).ask(["a", "b"], lambda _: None)

    def test_cancel_hangs_up(self):
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def reply(handler):
            self.say(handler, {"content": "a"}, end="")
            started.set()
            release.wait(10)
        chat, result = self.serve(reply), []

        def ask():
            try:
                chat.ask(["a"], lambda _: None)
            except (OSError, RuntimeError) as exc:
                result.append(exc)
        thread = threading.Thread(target=ask)
        thread.start()
        self.assertTrue(started.wait(5))
        chat.cancel()
        thread.join(5)
        self.assertEqual((thread.is_alive(), len(result)), (False, 1))


if __name__ == "__main__":
    unittest.main()

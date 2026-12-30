import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_process as ep  # noqa: E402

SERVER = """import signal, socket, sys, time
if "stubborn" in sys.argv: signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(float(sys.argv[1]))
s = socket.create_server(("127.0.0.1", int(sys.argv[2])))
time.sleep(60)
"""


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class ProcessTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "server.py").write_text(SERVER)

    def launcher(self, name, *lines):
        path = self.root / name
        path.write_text("\n".join(lines) + "\n")
        return str(path)

    def serve(self, port, wait=0, more=""):
        return f'"{sys.executable}" "{self.root}/server.py" {wait} {port} {more}'

    def start(self, launcher, marked=True):
        env = {**os.environ, **({ep.MARK: launcher} if marked else {})}
        process = subprocess.Popen(["bash", launcher], env=env, start_new_session=True)

        def end():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except OSError:
                pass
            process.wait()
        self.addCleanup(end)
        return process

    def until(self, check):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            if found := check():
                return found
            time.sleep(.05)
        self.fail("timed out")

    def served(self, launcher, **more):
        return self.until(lambda: next((r for r in ep.running({launcher}, **more) if r.port), None))

    def test_engine_is_found_on_any_port_and_stopped_alone(self):
        ports = free_port(), free_port()
        ours, other = self.launcher("a b.sh", self.serve(ports[0]), "sleep 60"), self.launcher("other.sh", self.serve(ports[1]))
        self.start(ours)
        self.start(other)
        item, bystander = self.served(ours), self.served(other)
        self.assertEqual((item.port, bystander.port), ports)
        self.assertIn(str(item.pid), ep.port_user(ports[0]))
        self.assertEqual(ep.stop(ours), [])
        self.assertEqual(ep.running({ours}), [])
        self.assertEqual(ep.port_user(ports[0]), "")
        self.assertEqual(self.served(other).pid, bystander.pid)

    def test_loading_engine_has_no_port_and_can_be_stopped(self):
        launcher = self.launcher("slow.sh", self.serve(free_port(), wait=50))
        self.start(launcher)
        item = self.until(lambda: ep.running({launcher}))[0]
        self.assertEqual(item.port, 0)
        self.assertEqual(ep.stop(launcher), [])

    def test_the_port_named_by_the_script_wins_over_helpers(self):
        low, high = sorted((free_port(), free_port()))
        launcher = self.launcher("two.sh", self.serve(low) + " &", self.serve(high))
        self.start(launcher)
        self.until(lambda: ep.answers(low) and ep.answers(high))
        self.assertEqual(self.served(launcher).port, low)
        self.assertEqual(self.served(launcher, ports={launcher: high}).port, high)

    def test_engine_started_by_hand_is_recognized(self):
        port = free_port()
        launcher = self.launcher("hand.sh", self.serve(port), "true")
        self.start(launcher, marked=False)
        self.assertEqual(self.served(launcher).port, port)
        self.assertEqual(ep.stop(launcher), [])
        self.assertFalse(ep.answers(port))

    def test_a_program_that_ignores_the_request_is_killed(self):
        launcher = self.launcher("stubborn.sh", self.serve(free_port(), more="stubborn"))
        self.start(launcher)
        self.served(launcher)
        self.assertEqual(ep.stop(launcher, grace=.5), [])
        self.assertEqual(ep.running({launcher}), [])

    def test_the_app_never_counts_itself(self):
        launcher = self.launcher("self.sh", "true")
        code = f"import sys; sys.path.insert(0, {str(Path(ep.__file__).parent)!r}); import engine_process as e; print(e.running({{{launcher!r}}}))"
        out = subprocess.run([sys.executable, "-c", code], env={**os.environ, ep.MARK: launcher}, capture_output=True, text=True)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)

    def test_ports_are_read_from_scripts(self):
        inner = self.launcher("inner.sh", 'exec server --port "${MY_PORT:-9001}"')
        for text, port in (
                ("llama-server -m x.gguf --port 8081", 8081),
                ('PORT="${PORT:-9000}"\nserver --port "$PORT"', 9000),
                ("vllm serve org/model --port=8002", 8002),
                ("docker run --rm -p 127.0.0.1:8090:80 image", 8090),
                ("docker run -p 8091:8080 image --port 8080", 8091),
                ("OLLAMA_HOST=0.0.0.0 server --bind 0.0.0.0:7000", 7000),
                ("API_PORT=7100 ./start", 7100),
                (f'bash "{inner}"', 9001),
                ("mkdir -p 8080\nserver # --port 1", 0),
                ('server --port "$UNKNOWN"', 0),
                ("server --port 99999", 0)):
            self.assertEqual(ep.launcher_port(self.launcher("go.sh", text), self.root), port, text)

    def test_first_installed_terminal_is_used(self):
        command = ep.in_terminal(lambda name: name in ("konsole", "xterm"), "My model", "/x y", ["bash", "/x y/go.sh"])
        self.assertEqual(command, ["konsole", "--workdir", "/x y", "-p", "tabtitle=My model", "-e", "bash", "/x y/go.sh"])
        with self.assertRaisesRegex(OSError, "No terminal"):
            ep.in_terminal(lambda _: None, "", "/", [])

    def test_context_length_from_the_command_line(self):
        for words, length in ((("--ctx", "262144"), 262144), (("--ctx-size=8192",), 8192), (("-c", "32k"), 32768), (("--max-model-len", "4096"), 4096),
                              (("-c", "0"), 0), (("-c",), 0), (("--port", "8080"), 0)):
            with subprocess.Popen([sys.executable, "-c", "print(flush=True); input()", *words], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as run:
                run.stdout.readline()
                self.assertEqual(ep.context((999999999, run.pid)), length, words)
                run.communicate(b"\n")


if __name__ == "__main__":
    unittest.main()

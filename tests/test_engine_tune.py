import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_process  # noqa: E402
import engine_tune as et  # noqa: E402

FAKE = Path(__file__).resolve().parent / "fake_engine.py"


def result(read=1000, write=100, noise=.01, right=True):
    return {"prefill": {"1024": read, "4096": read}, "decode": write, "first": 1, "noise": noise, "right": right, "activity": {}}


class TuneTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.key = str(self.root / "go.sh")
        Path(self.key).write_text(f'exec "{sys.executable}" "{FAKE}" {self.port}\n')
        self.addCleanup(engine_process.stop, self.key, 2, 2)

    def spec(self, **more):
        env = {"FAKE_ASKED": str(self.root / "asked"), **more.pop("env", {})}
        return {"launcher": self.key, "name": "Fake", "kind": "pyroclast", "port": self.port, "context": 8192, "env": env,
                "candidates": et.candidates("pyroclast", 2, "")[:5], "fingerprint": "x", "tuned_file": str(self.root / "tuned.json"),
                "stop": [], "restore": None, "terminal": False, "rounds": 1, "sizes": [1024, 4096], **more}

    def tuner(self, **more):
        tuner = et.Tuner(et.begin(self.root / "state", self.spec(**more)), lambda _: None)
        tuner.poll, tuner.settle = .05, 0
        return tuner

    def environ(self):
        pid = next(iter(engine_process.running({self.key}))).pid
        return Path(f"/proc/{pid}/environ").read_bytes().decode().split("\0")

    def test_whole_run_keeps_what_helps_and_leaves_the_tuned_model_on(self):
        before = Path(self.key).read_bytes()
        tuner = self.tuner()
        self.assertTrue(tuner.run(), tuner.state["step"])
        entry = et.load_tuned(self.root / "tuned.json")[self.key]
        self.assertEqual(entry["settings"], {"PYROCLAST_BESIDE": "2", "PYROCLAST_READ_AHEAD": "1"})
        self.assertEqual([round(g, 2) for g in et.gains(entry["before"], entry["after"])], [1.2, 1.1])
        self.assertIn("PYROCLAST_BESIDE=2", self.environ())
        self.assertNotIn("PYROCLAST_STAMPS=1", self.environ())
        kinds = [item["kind"] for item in tuner.state["starts"]]
        self.assertEqual((kinds[:2], kinds[-2:], kinds.count("trial")), (["trace", "baseline"], ["recheck", "final"], 5))
        broken = next(item for item in tuner.state["starts"] if item["test"] == ["PYROCLAST_EXPERT_TAILS", "0"])
        self.assertIn("not enough free memory", broken["error"])
        # The restarted model saw the results of the test before, and only settings from the list were tried.
        asked = (self.root / "asked").read_text().split("=====")
        self.assertIn("PYROCLAST_READ_AHEAD=1: prefill 1K 6,000 tok/s", "".join(asked[1:]))
        self.assertIn("usual settings: prefill", asked[0])
        self.assertEqual(Path(self.key).read_bytes(), before)
        text = "\n".join(entry["findings"])
        for part in ("waiting for the other card", "outside the card's own steps", "works 50% longer", "5 settings tested: 2 helped"):
            self.assertIn(part, text)
        self.assertIn("90 of 100 target experts", entry["route"][0])

    def test_nothing_helps(self):
        tuner = self.tuner(env={"FAKE_MODE": "flat"}, candidates=et.candidates("pyroclast", 2, "")[:2])
        self.assertTrue(tuner.run())
        entry = tuner.state["entry"]
        self.assertEqual((entry["settings"], entry["after"]), ({}, None))
        self.assertIn("keeps its usual", et.headline(entry))
        self.assertTrue(engine_process.running({self.key}))

    def test_goes_on_after_it_was_killed(self):
        path = et.begin(self.root / "state", self.spec(env={"FAKE_PACE": ".05"}))
        command = [sys.executable, str(FAKE.parents[1] / "engine_tune.py"), "run", str(path)]
        first = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, start_new_session=True)
        self.addCleanup(first.wait)
        self.addCleanup(first.kill)
        end = time.monotonic() + 60
        while len(et.read_json(path)["starts"]) < 3 and time.monotonic() < end:
            time.sleep(.05)
        self.assertTrue(et.alive(self.root / "state"))
        first.send_signal(signal.SIGHUP)  # its window is closed
        time.sleep(.2)
        self.assertIsNone(first.poll())
        os.kill(first.pid, signal.SIGKILL)
        first.wait()
        self.assertFalse(et.alive(self.root / "state"))
        done = et.read_json(path)["starts"]
        self.assertEqual(et.read_json(path)["status"], "running")
        again = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        state = et.read_json(path)
        self.assertEqual((state["status"], state["starts"][:len(done)]), ("done", done))
        self.assertEqual(state["entry"]["settings"], {"PYROCLAST_BESIDE": "2", "PYROCLAST_READ_AHEAD": "1"})

    def test_stopping_brings_back_what_ran(self):
        tuner = self.tuner(restore={"launcher": self.key, "name": "Fake", "env": {"OLD": "1"}})
        perform = tuner.perform

        def once(*step):
            perform(*step)
            (tuner.path.parent / "cancel").touch()
        with patch.object(tuner, "perform", once):
            self.assertFalse(tuner.run())
        self.assertEqual(tuner.state["status"], "cancelled")
        self.assertFalse((self.root / "tuned.json").exists())
        end = time.monotonic() + 10
        while not engine_process.running({self.key}) and time.monotonic() < end:
            time.sleep(.1)
        self.assertIn("OLD=1", self.environ())

    def test_an_engine_that_does_not_start_is_a_failure(self):
        Path(self.key).write_text("echo unknown model architecture; exit 1\n")
        tuner = self.tuner(kind="llama")
        self.assertFalse(tuner.run())
        self.assertEqual(tuner.state["status"], "failed")
        self.assertIn("cannot read this model", tuner.state["step"])
        self.assertIn("stopped, as it was", tuner.state["step"])

    def test_what_counts_as_better(self):
        for after, keep in ((result(1100, 100), True), (result(1010, 100), False), (result(1100, 90), False), (result(1100, 100, .2), False),
                            (result(1100, 100, right=False), False), (result(900, 100), False)):
            self.assertEqual(et.better(result(), after)[0], keep, after)
        self.assertGreater(et.average(result(), result(1200))["noise"], .05)

    def test_settings_to_try(self):
        every = et.candidates("pyroclast", 2, 'export PYROCLAST_GDP_TP="${PYROCLAST_GDP_TP:-1}"\nexport PYROCLAST_CHAINS=31')
        names = [name for name, *_ in every]
        self.assertIn("PYROCLAST_GDP_TP", names)
        self.assertNotIn("PYROCLAST_CHAINS", names)  # the script sets it itself
        self.assertEqual(len(set(names)), len(set(names[:len(set(names))])))
        self.assertNotIn("PYROCLAST_BESIDE", [name for name, *_ in et.candidates("pyroclast", 1, "")])
        self.assertEqual({name for name, *_ in et.candidates("llama", 1, "llama-server -ub 512")}, {"LLAMA_ARG_FLASH_ATTN"})
        self.assertEqual(et.candidates("vllm", 1, "vllm serve x"), [])
        self.assertTrue(et.candidates("vllm", 1, "vllm serve x ${TOKENBURNER_OPTIONS:-}"))
        self.assertEqual(et.candidates("", 2, ""), [])
        self.assertEqual(et.environment({"A": "1", "--b": "2"}), {"A": "1", "TOKENBURNER_OPTIONS": "--b 2"})

    def test_advice_is_limited_to_the_list(self):
        left = et.candidates("pyroclast", 2, "")
        self.assertEqual(et.chosen("Because.\nNEXT: PYROCLAST_BESIDE=2", left), ["PYROCLAST_BESIDE", "2"])
        self.assertEqual(et.chosen("**NEXT: `PYROCLAST_BESIDE=2`**", left), ["PYROCLAST_BESIDE", "2"])
        self.assertEqual(et.chosen("NEXT: DONE", left), "done")
        for bad in ("NEXT: LD_PRELOAD=/x.so", "NEXT: PYROCLAST_BESIDE=9", "no idea", ""):
            self.assertIsNone(et.chosen(bad, left))

    def test_speed_without_the_engines_own_timings(self):
        class Answer:
            status = 200
            __enter__, __exit__ = lambda self: self, lambda *_: None

            def __iter__(self):
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n'
                time.sleep(.1)
                yield b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":11}}\n'
        with patch.object(et.http.client, "HTTPConnection") as link:
            link.return_value.getresponse.return_value = Answer()
            found = et.chat(1, "x", 5)
        self.assertEqual((found["text"], found["read"], found["wrote"]), ("a", 100, 11))
        self.assertTrue(60 < found["write_rate"] <= 101, found)

    def test_damaged_files(self):
        path = self.root / "tuned.json"
        path.write_text(json.dumps({"a": {"settings": {"X": "1"}}, "b": 5, "c": {"settings": {"X": 1}}}))
        self.assertEqual(list(et.load_tuned(path)), ["a"])
        path.write_text("[broken")
        self.assertEqual(et.load_tuned(path), {})
        self.assertEqual(et.states(self.root / "nowhere"), {})


if __name__ == "__main__":
    unittest.main()

import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_launch as el  # noqa: E402

GIB = 2**30


class LaunchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def file(self, name, text="x", program=False):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if program:
            path.chmod(0o755)
        return path

    def test_model_that_the_user_chooses(self):
        for name in ("a/Foo-7B-Q8_0.gguf", "a/mmproj-F16.gguf", "a/mtp-Foo-7B.gguf", "a/Foo-DFlash2-Q4_0.gguf", "a/notes.txt",
                     "b/Big-70B-Q4_K_M-00001-of-00002.gguf", "b/Big-70B-Q4_K_M-00002-of-00002.gguf", "c/Half-9B-00001-of-00002.gguf",
                     "hub/models--org--Bar-8B-AWQ/snapshots/abc/config.json", "hub/models--org--Bar-8B-AWQ/snapshots/abc/model.safetensors"):
            self.file(name)
        big, bar = self.root / "b/Big-70B-Q4_K_M-00001-of-00002.gguf", self.root / "hub/models--org--Bar-8B-AWQ/snapshots/abc"
        for name, kind, found in (("a/Foo-7B-Q8_0.gguf", "llama", ("Foo 7B  ·  Q8_0", 1, "gguf")),
                                  ("b/Big-70B-Q4_K_M-00002-of-00002.gguf", "pyroclast", ("Big 70B  ·  Q4_K_M", 2, "gguf")),
                                  (bar / "model.safetensors", "vllm", ("Bar 8B  ·  AWQ", 1, "folder")), (bar, "", ("Bar 8B  ·  AWQ", 1, "folder"))):
            model = el.chosen_model(self.root / name, kind)
            self.assertEqual((model.name(), model.size, model.kind), found)
        self.assertEqual(el.chosen_model(self.root / "b/Big-70B-Q4_K_M-00002-of-00002.gguf", "").path, str(big))  # engines want the first part
        for name, kind, why in (("a/mmproj-F16.gguf", "", "only helps"), ("a/mtp-Foo-7B.gguf", "", "only helps"), ("a/Foo-DFlash2-Q4_0.gguf", "", "only helps"),
                                ("c/Half-9B-00001-of-00002.gguf", "llama", "Parts"), ("a/notes.txt", "llama", "not a model"),
                                ("a/Foo-7B-Q8_0.gguf", "vllm", "safetensors"), (bar / "model.safetensors", "llama", "gguf file")):
            with self.assertRaisesRegex(ValueError, why):
                el.chosen_model(self.root / name, kind)

    def test_server_and_script(self):
        model = el.Model(str(self.root / "my models/Foo-7B-Q8_0.gguf"), 40 * GIB, "gguf")
        self.assertEqual(el.server([self.root], ["Fast"]).kind, "")
        program = self.file("one/build/bin/llama-server", "#!/bin/sh\necho '-fit,  --fit [on|off]  fit'\n", True)
        old = self.file("two/build/bin/llama-server", "#!/bin/sh\necho '--fit-ctx N'\n", True)
        text = el.script("Fast", self.root, el.server([self.root / "one"]), model, 8081, 8192, 2)
        self.assertEqual(el.server([self.root / "one"]), el.Server("llama", str(program), True))
        self.assertEqual(text.splitlines()[2:], [f"exec {program} \\", f"  --model '{model.path}' \\", "  --host 127.0.0.1 --port 8081 \\",
                                                 '  --ctx-size "${TOKENBURNER_CTX:-8192}" \\', '  --parallel "${TOKENBURNER_SLOTS:-2}"'])
        self.assertEqual(el.problem(text), "")
        self.assertIn("--n-gpu-layers 0", el.script("Fast", self.root, el.server([old.parents[2]]), model, 8081, layers=0))
        self.file("three/.venv/bin/vllm", "", True)
        text = el.script("vLLM", self.root, el.server([self.root / "three"]), model, 8000, split=4)
        for part in ("--tensor-parallel-size 4", "--host 127.0.0.1 --port 8000", '--max-model-len "${TOKENBURNER_CTX:-32768}"'):
            self.assertIn(part, text)
        self.assertEqual(el.problem(text), "")
        self.assertIn("cannot read", el.problem("exec server 'open\n"))

    def test_main_folder_of_an_engine(self):
        for path in "llama.cpp/build-rocm/bin/llama-server", "Pyro/target/release/pyroclast", "v/.venv/bin/vllm", "home/bin/llama-server":
            (self.root / path).parent.mkdir(parents=True)
            (self.root / path).write_text("")
            (self.root / path).chmod(0o755)
        (self.root / "new/.git").mkdir(parents=True)
        for folder in "new/build", "other/bin":
            (self.root / folder).mkdir(parents=True)
        with patch.object(el, "HOME", self.root / "home"):
            for folder, wanted in (("llama.cpp/build-rocm/bin", "llama.cpp"), ("llama.cpp/build-rocm", "llama.cpp"), ("llama.cpp", "llama.cpp"),
                                   ("Pyro/target/release", "Pyro"), ("Pyro/target", "Pyro"), ("v/.venv/bin", "v"), ("new/build", "new"),
                                   ("other/bin", "other/bin"), ("home/bin", "home/bin")):
                self.assertEqual(el.main_folder(self.root / folder), self.root / wanted)
        self.assertEqual(el.program([self.root / "Pyro"])[0], "pyroclast")
        self.assertEqual(el.program([self.root / "other"]), ("", ""))

    def test_pyroclast(self):
        model = el.Model("/m/Foo-7B-Q8_0.gguf", 40 * GIB, "gguf")
        program = self.file("p/target/release/pyroclast", "", True)
        found = el.server([self.root / "p"], ["Mine"])
        self.assertEqual(found, el.Server("pyroclast", str(program)))
        self.assertEqual(el.script("Mine", self.root, found, model, 7878).splitlines()[2:],
                         [f"exec {program} serve \\", "  --model /m/Foo-7B-Q8_0.gguf \\", "  --bind 127.0.0.1 --port 7878 \\",
                          '  --ctx "${TOKENBURNER_CTX:-32768}" \\', '  --slots "${TOKENBURNER_SLOTS:-1}"'])

    def test_safe_values(self):
        self.file("m/config.json", '{"text_config": {"max_position_embeddings": 4096}}')
        self.assertEqual(el.safe_context(el.Model(str(self.root / "m"), 1, "folder")), 4096)
        for text in ("[]", "{broken", '{"max_position_embeddings": 131072}'):
            self.file("m/config.json", text)
            self.assertEqual(el.safe_context(el.Model(str(self.root / "m"), 1, "folder")), 32768)
        self.assertEqual(el.safe_context(el.Model("/m/Foo.gguf", 1, "gguf")), 32768)
        model = el.Model("/m", 40 * GIB, "folder")
        self.assertEqual([el.safe_cards(model, cards) for cards in ([], [24 * GIB], [24 * GIB] * 6, [96 * GIB] * 2)], [1, 1, 4, 1])

    def gguf(self, name, **facts):
        """A .gguf file with only a header."""
        def text(value):
            return struct.pack("<Q", len(value)) + value.encode()

        def item(value):
            if isinstance(value, str):
                return 8, text(value)
            if isinstance(value, bool):
                return 7, struct.pack("<?", value)
            if isinstance(value, list):
                kinds = [item(part) for part in value]
                return 9, struct.pack("<IQ", kinds[0][0], len(kinds)) + b"".join(data for _, data in kinds)
            return 4, struct.pack("<I", value)
        facts = {"general.architecture": "foo", **{"foo." + key.replace("__", "."): value for key, value in facts.items()}, "tokenizer.x": "end"}
        path = self.root / name
        path.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 0, len(facts)) + b"".join(
            text(key) + struct.pack("<I", item(value)[0]) + item(value)[1] for key, value in facts.items()))
        return path

    def test_what_a_model_needs(self):
        usual = {"context_length": 32768, "block_count": 32, "embedding_length": 4096, "attention__head_count": 32, "attention__head_count_kv": 8}
        for facts, found in ((usual, (32768, 32 * 8 * 128 * 2 * 2)), ({**usual, "attention__head_count_kv": [0, 8] * 16}, (32768, 16 * 8 * 256 * 2)),
                             ({**usual, "attention__recurrent_layers": [True, True, True, False] * 8}, (32768, 8 * 8 * 256 * 2)), ({}, (0, 0))):
            self.assertEqual(el.needs(el.Model(str(self.gguf("x.gguf", **facts)), 1, "gguf")), found)
        whole = self.gguf("x.gguf", **usual).read_bytes()
        for size in range(0, len(whole), 7):  # a damaged file is no error
            (self.root / "cut.gguf").write_bytes(whole[:size])
            el.needs(el.Model(str(self.root / "cut.gguf"), 1, "gguf"))
        self.file("m/config.json", '{"max_position_embeddings": 8192, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096}')
        self.assertEqual(el.needs(el.Model(str(self.root / "m"), 1, "folder")), (8192, 32 * 8 * 128 * 2 * 2))

    def test_memory_is_checked_before_the_start(self):
        each = 131072  # bytes for each token: 2 GiB for 16384
        model = el.Model("/m", 20 * GIB, "gguf")
        old, vllm, new, pyro = el.Server("llama", "x", False), el.Server("vllm", "x"), el.Server("llama", "x"), el.Server("pyroclast", "x")
        card = ([24 * GIB], 32 * GIB)
        with patch.object(el, "needs", lambda _: (0, each)):
            for found, context, less in ((old, 16384, 0), (old, 32768, 16384), (vllm, 16384, 4096), (new, 131072, 0), (pyro, 131072, 0), (pyro, 262144, 32768)):
                why, tokens = el.memory_problem(found, model, context, card, card)
                self.assertEqual((tokens, bool(why)), (less, bool(less)), (found.kind, context, why))
            self.assertIn("Start with 16,384 tokens", el.memory_problem(old, model, 32768, card, card)[0])
            self.assertIn("Close other programs", el.memory_problem(old, model, 16384, ([2 * GIB], 32 * GIB), card)[0])
            self.assertIn("too large", el.memory_problem(old, el.Model("/m", 40 * GIB, "gguf"), 16384, card, card)[0])
            self.assertIn("split it over more", el.memory_problem(vllm, el.Model("/m", 40 * GIB, "folder"), 16384, *[([24 * GIB] * 2, 0)] * 2)[0])
            self.assertEqual(el.memory_problem(old, model, 10**6, ([], 1), ([], 1)), ("", 0))
            self.assertIn("too large", el.memory_problem(el.Server("", ""), el.Model("/m", 90 * GIB, "gguf"), 0, card, card)[0])

    def test_shorter_context_after_running_out_of_memory(self):
        path = str(self.file("a.sh", 'x --ctx-size "${TOKENBURNER_CTX:-16384}"'))
        with patch.dict(os.environ):
            os.environ.pop("TOKENBURNER_CTX", None)
            self.assertIn("change 16,384 to 8,192", el.shorter_context(path, "CUDA out of memory"))
            os.environ["TOKENBURNER_CTX"] = "65536"
            self.assertIn("change 65,536 to 32,768", el.shorter_context(path, "CUDA out of memory"))
            self.assertEqual(el.shorter_context(path, "address already in use"), "")
            self.assertEqual(el.shorter_context(str(self.file("b.sh", "x")), "CUDA out of memory"), "")

    def test_engine_that_the_app_does_not_know(self):
        model = el.Model("/m/a b/Foo.gguf", 1, "gguf")
        for programs, best in ((["/o/bench", "/o/odd-server"], "/o/odd-server"), (["/o/bench", "/o/odd"], "/o/odd"), (["/o/x"], "/o/x"),
                               (["/o/bench", "/o/quantize"], ""), ([], "")):
            self.assertEqual(el.likely_program("Odd", "/src/thing", programs), best)
            command = el.guess("Odd", "/src/thing", programs)
            self.assertEqual(el.command_problem(command) == "", bool(best), command)
        text = el.script("Odd", self.root, el.Server("", ""), model, 8123, command='echo "${MODEL}" $PORT')
        self.assertEqual(subprocess.run(["bash", "-c", text], capture_output=True, text=True).stdout, "/m/a b/Foo.gguf 8123\n")
        for command, why in (("x --port $PORT", "MODEL"), ('x "$MODEL"', "PORT"), ("x $MODELS $PORT", "MODEL"), ("", "does not start"), ("x '$MODEL $PORT", "cannot read")):
            self.assertIn(why, el.command_problem(command))

    def test_home_folder_with_odd_names(self):
        with patch.object(el, "HOME", Path("/home/a b")):
            text = el.quoted("/home/a b/x y/$(touch z).gguf")
        self.assertEqual(subprocess.run(["bash", "-c", f"HOME='/home/a b'; printf %s {text}"], capture_output=True, text=True).stdout,
                         "/home/a b/x y/$(touch z).gguf")

    def test_save_never_replaces(self):
        model = el.Model("/m/Foo-7B-Q8_0.gguf", 1, "gguf")
        first, second = (Path(el.save(self.root / "new", "My/Engine", model, text)) for text in ("one", "two"))
        self.assertEqual((first.name, second.name), ("my-engine-foo-7b-q8-0.sh", "my-engine-foo-7b-q8-0-2.sh"))
        self.assertEqual((first.read_text(), second.read_text()), ("one\n", "two\n"))

    def test_answer_of_the_model(self):
        model = el.Model("/m/Foo-7B.gguf", 1, "gguf")
        self.assertEqual(el.answered('Not sure.\nSCRIPT:\n```bash\n#!/usr/bin/env bash\nexec /x/serve -m "$MODEL" -p "$PORT"\n```'),
                         ("Not sure.", 'exec /x/serve -m "$MODEL" -p "$PORT"'))
        for bad in ("No idea.\nSCRIPT: none", "SCRIPT:\nsudo x $MODEL $PORT", "SCRIPT:\necho 'open $MODEL $PORT", "SCRIPT:\nx -m /m/Foo.gguf", "Just words"):
            self.assertEqual(el.answered(bad)[1], "", bad)
        self.file("README.md", "# Odd\nhello\n## Serving\nrun ./serve\n## License\nMIT\n")
        prompt = el.for_model("Odd", self.root, ["/x/serve"], model, [24 * GIB], 8000)
        self.assertIn("run ./serve", prompt)
        self.assertNotIn("MIT", prompt)

    def test_hints(self):
        for text, part in (("ggml: CUDA out of memory", "free memory"), ("couldn't bind HTTP server socket", "port"),
                           ("unknown model architecture: 'x'", "cannot read this model"), ("error: invalid argument: --foo", "options"),
                           ("libfoo.so: error while loading shared libraries", "library"), ("check_tensor_dims: tensor 'a' not found", "part that it expects"), ("all fine", "")):
            self.assertIn(part, el.hint(text)) if part else self.assertEqual(el.hint(text), "")


if __name__ == "__main__":
    unittest.main()

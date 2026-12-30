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

    def test_models_without_helpers_and_unfinished_ones(self):
        for name in ("a/Foo-7B-Q8_0.gguf", "a/mmproj-F16.gguf", "a/mtp-Foo-7B.gguf", "a/Foo-DFlash2-Q4_0.gguf", "a/notes.txt",
                     "b/Big-70B-Q4_K_M-00001-of-00002.gguf", "b/Big-70B-Q4_K_M-00002-of-00002.gguf", "c/Half-9B-00001-of-00002.gguf",
                     "hub/models--org--Bar-8B-AWQ/snapshots/abc/config.json", "hub/models--org--Bar-8B-AWQ/snapshots/abc/model.safetensors"):
            self.file(name)
        found = el.find_models([self.root, self.root / "a", self.root / "missing"])
        self.assertEqual([(m.name(), m.size, m.kind) for m in found],
                         [("Bar 8B  ·  AWQ", 1, "folder"), ("Big 70B  ·  Q4_K_M", 2, "gguf"), ("Foo 7B  ·  Q8_0", 1, "gguf")])
        self.assertIsNone(el.model_at(self.root / "c/Half-9B-00001-of-00002.gguf"))
        self.assertEqual(el.model_at(self.root / "b/Big-70B-Q4_K_M-00002-of-00002.gguf"), found[1])

    def test_server_and_script(self):
        model = el.Model(str(self.root / "my models/Foo-7B-Q8_0.gguf"), 40 * GIB, "gguf")
        self.assertEqual(el.server([self.root], ["Fast"]).kind, "")
        program = self.file("one/build/bin/llama-server", "#!/bin/sh\necho '-fit,  --fit [on|off]  fit'\n", True)
        old = self.file("two/build/bin/llama-server", "#!/bin/sh\necho '--fit-ctx N'\n", True)
        text = el.script("Fast", self.root, el.server([self.root / "one"]), model, 8081)
        self.assertEqual(el.server([self.root / "one"]), el.Server("llama", str(program), True))
        self.assertIn(f"exec {program} \\\n  --model '{model.path}' \\\n  --host 127.0.0.1 --port 8081 \\\n", text)
        self.assertNotIn("gpu-layers", text)
        self.assertEqual(el.problem(text), "")
        self.assertIn("--n-gpu-layers 999", el.script("Fast", self.root, el.server([old.parents[2]]), model, 8081))
        self.file("three/.venv/bin/vllm", "", True)
        vllm = el.server([self.root / "three"])
        self.assertIn("--tensor-parallel-size 4", el.script("vLLM", self.root, vllm, model, 8000, [24 * GIB] * 6))
        self.assertNotIn("--tensor-parallel-size", el.script("vLLM", self.root, vllm, model, 8000, [96 * GIB] * 2))
        unknown = el.script("Odd", self.root, el.Server("", ""), model, 8081)
        self.assertIn("does not start anything", el.problem(unknown))
        self.assertEqual(el.problem(unknown + "./server --port 8081\n"), "")
        self.assertIn("cannot read", el.problem("exec server 'open\n"))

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
        notes, text = el.answered("Not sure.\nSCRIPT:\n```bash\n#!/usr/bin/env bash\nexec /x/serve -m /m/Foo-7B.gguf\n```", "Odd", model)
        self.assertEqual(notes, "Not sure.")
        self.assertEqual(text, f"#!/usr/bin/env bash\n{el.MARKER} Odd with Foo 7B\nexec /x/serve -m /m/Foo-7B.gguf\n")
        for bad in ("No idea.\nSCRIPT: none", "SCRIPT:\nsudo x", "SCRIPT:\necho 'open", "Just words"):
            self.assertEqual(el.answered(bad, "Odd", model)[1], "", bad)
        self.file("README.md", "# Odd\nhello\n## Serving\nrun ./serve\n## License\nMIT\n")
        prompt = el.for_model("Odd", self.root, ["/x/serve"], ["--port"], model, 8081, [24 * GIB], 8000)
        self.assertIn("run ./serve", prompt)
        self.assertNotIn("MIT", prompt)

    def test_hints(self):
        for text, part in (("ggml: CUDA out of memory", "free memory"), ("couldn't bind HTTP server socket", "port"),
                           ("unknown model architecture: 'x'", "cannot read this model"), ("error: invalid argument: --foo", "options"),
                           ("libfoo.so: error while loading shared libraries", "library"), ("check_tensor_dims: tensor 'a' not found", "part that it expects"), ("all fine", "")):
            self.assertIn(part, el.hint(text)) if part else self.assertEqual(el.hint(text), "")


if __name__ == "__main__":
    unittest.main()

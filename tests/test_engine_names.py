import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine_names import tell_apart  # noqa: E402

SHOWN = "llama.cpp Qwen4 35B UD Q4_K_XL  ·  MTP"


class NameTests(unittest.TestCase):
    def names(self, *paths, engines=None):
        given = dict(zip(paths, engines or ["/e/llama.cpp"] * len(paths)))
        found = tell_apart(given, SHOWN)
        self.assertEqual(len(set(found.values())), len(paths), found)
        return [found[path] for path in paths]

    def test_script_names(self):
        self.assertEqual(self.names("/l/launch-qwen4.sh", "/l/launch-qwen4-long-context.sh", "/l/qwen4-ud-q4kxl-fast.sh"),
                         ["", "long context", "fast"])
        self.assertEqual(self.names("/l/qwen4.sh", "/l/qwen4 (copy).sh", "/l/qwen4_2.sh"), ["", "copy", "2"])
        self.assertEqual(self.names("/l/qwen-32k.sh", "/l/qwen-128k.sh"), ["32k", "128k"])
        self.assertEqual(self.names("/l/qwen4-tp.sh", "/l/qwen4.sh"), ["tp", ""])  # not hidden by the "tp" in MTP

    def test_engine_folder_says_more_than_the_script(self):
        self.assertEqual(self.names("/l/a.sh", "/l/b.sh", engines=("/e/llama.cpp", "/e/llama.cpp-vulkan")), ["", "vulkan"])
        self.assertEqual(self.names("/l/a.sh", "/l/b.sh", "/l/b-fast.sh", engines=("/e/llama.cpp", "/e/llama.cpp-vulkan", "/e/llama.cpp-vulkan")),
                         ["a", "b", "b fast"])

    def test_same_script_name_in_other_folders(self):
        self.assertEqual(self.names("/l/fast/run.sh", "/l/long/run.sh"), ["fast", "long"])
        self.assertEqual(self.names("/l/a/x/run.sh", "/l/b/x/run.sh", engines=(None, None)), ["a", "b"])

    def test_always_unique(self):
        self.assertEqual(self.names("/l/fast-long.sh", "/l/long-fast.sh"), ["fast-long", "long-fast"])
        self.names("/l/qwen4-fast.sh", "/l/qwen4_fast.sh")
        self.names("/l/qwen4-35b.sh", "/l/qwen4.sh")
        self.names("/a/b/x.sh", "/b/a/x.sh")
        self.names("/l/模型.sh", "/l/модель.sh", "/l/---.sh", "/l/....sh")


if __name__ == "__main__":
    unittest.main()

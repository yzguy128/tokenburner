import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_icon as ei  # noqa: E402


def svg(shape, width=100):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="100">{shape}</svg>'


class IconTests(unittest.TestCase):
    def test_names(self):
        names = ["docs/hf-logo.svg", "ui/mcp/logo.svg", "tests/icon.png", "web/favicon.svg", "web/favicon.ico", "assets/logo_square.svg",
                 "assets/logo.png", "assets/model-logos/icon.svg", "docs/preview.png", "media/fast.svg", "logo.txt", ""]
        found = ei.candidates(names, "Fast.cpp")
        self.assertEqual(set(found), {"web/favicon.svg", "web/favicon.ico", "assets/logo_square.svg", "assets/logo.png"})
        self.assertEqual(found[0], "assets/logo_square.svg")
        self.assertEqual(ei.candidates(["media/fast.svg"], "fast"), ["media/fast.svg"])

    def test_pictures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp, "repo")
            root.mkdir()
            subprocess.run(["git", "init", "-q", root], check=True)

            def find(**files):
                for old in root.glob("*.svg"):
                    old.unlink()
                for name, text in files.items():
                    (root / f"{name}.svg").write_text(text)
                subprocess.run(["git", "-C", root, "add", "-A"], check=True)
                return ei.find(root, "fast", temp)
            red = '<circle cx="50" cy="50" r="40" fill="#e04020"/>'
            self.assertEqual(find(icon="no picture", logo=svg(red)), str(root / "logo.svg"))
            self.assertEqual(find(logo=svg(red, 400)), "")
            self.assertEqual(find(logo=svg('<rect width="100" height="100"/>')), "")
            self.assertEqual(find(), "")
            tile = find(logo=svg('<circle cx="50" cy="50" r="40"/>'))
            self.assertEqual((Path(tile).name, ei.look(Path(tile))), ("icon.png", "good"))


if __name__ == "__main__":
    unittest.main()

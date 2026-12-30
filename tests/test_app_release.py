import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_release  # noqa: E402
import engine_update  # noqa: E402


class ReleaseTests(unittest.TestCase):
    def ask(self, answer, version="1.1"):
        result = {"side_effect": answer} if isinstance(answer, Exception) else {"return_value": io.BytesIO(answer)}
        with patch("urllib.request.urlopen", **result), patch.object(app_release, "VERSION", version):
            return app_release.newer()

    def test_own_version_is_valid(self):
        self.assertTrue(app_release.numbers(app_release.VERSION))

    def test_only_a_newer_release_counts(self):
        for tag, found in (("v1.2", "1.2"), ("v1.10", "1.10"), ("2.0", "2.0"), ("v1.1.1", "1.1.1"),
                           ("v1.1", ""), ("v1.1.0", ""), ("v1.0", ""), ("v0.9", "")):
            self.assertEqual(self.ask(json.dumps({"tag_name": tag}).encode()), found, tag)
        self.assertEqual(self.ask(b'{"tag_name": "v1.10"}', "1.9"), "1.10")

    def test_no_usable_answer(self):
        for answer in (OSError("offline"), b"<html>", b"[]", b"{}", b'{"tag_name": null}', b'{"tag_name": "nightly"}',
                       b'{"tag_name": "v1.2 <b>"}'):
            self.assertIsNone(self.ask(answer), answer)

    def test_news_without_the_installing(self):
        notes = "## New\r\n\r\n- **Stars.** See [the guide](https://x.y/z).\r\n\r\n### Also\n\nUse `git`.\n\n## Update\n\nCopy the zip\n\n## Install\nmore"
        self.assertEqual(app_release.plain(notes), "•  Stars. See the guide.\n\nAlso\n\nUse git.")
        self.assertEqual(app_release.plain(None), "")
        found = [{"tag_name": "v1.2", "published_at": "2026-12-30T06:15:32Z", "body": "two"}, {"tag_name": "v1.10", "published_at": None, "body": None},
                 {"tag_name": "v1.1", "body": "own"}, {"tag_name": "v3.0", "prerelease": True}, {"tag_name": "nightly"}]
        with patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(found).encode())), patch.object(app_release, "VERSION", "1.1"):
            self.assertEqual(app_release.news(), [("1.10", "None", ""), ("1.2", "2026-12-30", "two")])
        with patch("urllib.request.urlopen", side_effect=OSError("offline")), self.assertRaisesRegex(RuntimeError, "offline"):
            app_release.news()


def sh(folder, *args):
    return subprocess.run(["git", "-C", str(folder), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


class InstallTests(unittest.TestCase):
    """A small app with the releases 1.1, 1.2 and 1.3, of which 1.3 cannot start."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        changes = patch.object(engine_update, "BACKUPS", root / "backups")
        changes.start()
        self.addCleanup(changes.stop)
        dev, self.mine = root / "dev", root / "mine"
        dev.mkdir()
        sh(dev, "init", "-q", "-b", "main")
        for version, code in (("1.1", "a = 1\nb = 1\nc = 1\nd = 1\n"), ("1.2", "a = 2\nb = 1\nc = 1\nd = 1\n"), ("1.3", "a = = 3\nb = 1\nc = 1\nd = 1\n")):
            (dev / "tokenburner.py").write_text(code)
            (dev / "README.md").write_text(version)
            sh(dev, "add", ".")
            sh(dev, "commit", "-q", "-m", version)
            sh(dev, "tag", "v" + version)
        sh(dev, "checkout", "-q", "v1.1")
        shutil.copytree(dev, self.mine, ignore=shutil.ignore_patterns(".git"))
        self.source = engine_update.Source("Tokenburner", self.mine, str(dev))

    def code(self):
        return (self.mine / "tokenburner.py").read_text()

    def test_copy_from_the_zip_keeps_the_users_changes(self):
        (self.mine / "README.md").unlink()  # left out of the zip
        (self.mine / "own.txt").write_text("mine")
        (self.mine / "tokenburner.py").write_text("a = 1\nb = 1\nc = 1\nd = 'mine'\n")
        commits = app_release.prepare("1.2", self.source, "1.1")
        self.assertEqual(([c.title for c in commits], self.code()), (["1.2"], "a = 1\nb = 1\nc = 1\nd = 'mine'\n"))
        self.assertEqual(sh(self.mine, "status", "--porcelain"), "M tokenburner.py\n?? own.txt")
        app_release.install(commits[0].id, self.source)
        self.assertEqual((self.code(), (self.mine / "README.md").read_text(), (self.mine / "own.txt").read_text()),
                         ("a = 2\nb = 1\nc = 1\nd = 'mine'\n", "1.2", "mine"))
        self.assertEqual(app_release.prepare("1.2", self.source, "1.1"), ())

    def test_a_version_that_cannot_start_is_taken_back(self):
        (self.mine / "README.md").write_text("my notes")
        commits = app_release.prepare("1.2", self.source, "1.1")
        with self.assertRaisesRegex(RuntimeError, "conflict with the update in: README.md"):
            app_release.install(commits[0].id, self.source)
        (self.mine / "README.md").write_text("1.1")
        (self.mine / "tokenburner.py").write_text("a = 1\nb = 1\nc = 1\nd = 'mine'\n")
        before = sh(self.mine, "rev-parse", "HEAD")
        with self.assertRaisesRegex(RuntimeError, "does not start here: SyntaxError.*\n.*put back"):
            app_release.install(app_release.prepare("1.3", self.source, "1.1")[0].id, self.source)
        self.assertEqual((self.code(), (self.mine / "README.md").read_text(), sh(self.mine, "rev-parse", "HEAD")),
                         ("a = 1\nb = 1\nc = 1\nd = 'mine'\n", "1.1", before))

    def test_no_half_clone_stays(self):
        with self.assertRaises(RuntimeError):
            app_release.prepare("1.2", self.source, "0.9")
        self.assertFalse((self.mine / ".git").exists())


if __name__ == "__main__":
    unittest.main()

import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_update as eu  # noqa: E402


def sh(folder, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=folder, check=True,
                          capture_output=True, text=True).stdout.strip()


class UpdateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.dev, self.mine = root / "dev", root / "mine"
        self.dev.mkdir()
        sh(self.dev, "init", "-q", "-b", "main")
        self.publish("one\n", "First")
        sh(root, "clone", "-q", str(self.dev), str(self.mine))

    def publish(self, text, message):
        (self.dev / "code").write_text(text)
        sh(self.dev, "add", "-A")
        sh(self.dev, "commit", "-q", "-m", message)

    def test_github_addresses(self):
        for text in ("https://github.com/a-b/c.d", "github.com/a-b/c.d/", "git@github.com:a-b/c.d.git", " https://www.github.com/a-b/c.d.git "):
            self.assertEqual(eu.github(text), ("https://github.com/a-b/c.d", ""))
        self.assertEqual(eu.github("https://github.com/a/b/tree/dev/x"), ("https://github.com/a/b", "dev/x"))
        self.assertIsNone(eu.github("  "))
        for text in ("a/b", "https://github.com/a", "https://gitlab.com/a/b", "https://github.com/a/..", "https://github.com/a/b/tree/-x",
                     "https://me:key@github.com/a/b", "--upload-pack=x", "https://github.com/a/b/issues"):
            with self.assertRaises(ValueError, msg=text):
                eu.github(text)

    def test_watched_clone_compares_with_its_own_commit(self):
        source = replace(eu.watched("Mine", str(self.mine), "github.com/a/b"), url=str(self.dev))
        self.assertEqual((source.folder, source.have), (self.mine, "HEAD"))
        self.publish("two\n", "Second")
        eu.fetch(source)
        self.assertEqual([c.title for c in eu.new_commits(source)], ["Second"])
        sh(self.mine, "pull", "-q")
        self.assertEqual(eu.new_commits(source), ())

    def test_watched_download_counts_from_the_first_look(self):
        with patch.object(eu, "TRACKERS", self.mine.parent / "trackers"):
            source = replace(eu.watched("Mine", None, "github.com/a/b/tree/main"), url=self.dev.as_uri())
            with self.assertRaises(RuntimeError):
                eu.fetch(replace(source, url=str(self.mine / "missing")))
            self.assertFalse(source.folder.exists())
            eu.fetch(source)
            self.assertEqual(eu.new_commits(source), ())
            self.publish("two\n", "Second")
            self.publish("three\n", "Third")
            eu.fetch(source)
            found = eu.new_commits(source)
            self.assertEqual([c.title for c in found], ["Third", "Second"])
            eu.mark_installed(source, found[0].id)
            self.assertEqual(eu.new_commits(source), ())

    def test_origin_of_a_folder(self):
        self.assertEqual(eu.origin(self.mine), "")  # not on GitHub
        self.assertEqual(eu.origin(self.dev), "")
        self.assertEqual(eu.origin(self.mine.parent), "")
        sh(self.mine, "remote", "set-url", "origin", "git@github.com:a/b.git")
        self.assertEqual(eu.origin(self.mine), "https://github.com/a/b")
        sh(self.mine, "update-ref", "refs/remotes/origin/dev", "HEAD")
        sh(self.mine, "checkout", "-q", "-b", "dev", "--track", "origin/dev")
        self.assertEqual(eu.origin(self.mine), "https://github.com/a/b/tree/dev")


if __name__ == "__main__":
    unittest.main()

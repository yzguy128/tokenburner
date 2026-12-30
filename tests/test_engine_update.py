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

    def test_undo_brings_back_code_changes_submodules_and_programs(self):
        root = self.mine.parent
        sub = root / "sub"
        sub.mkdir()
        sh(sub, "init", "-q", "-b", "main")
        (sub / "part").write_text("old part")
        sh(sub, "add", "-A")
        sh(sub, "commit", "-q", "-m", "Part")
        allow = "-c", "protocol.file.allow=always"
        sh(self.dev, *allow, "submodule", "add", "-q", str(sub), "sub")
        (self.dev / ".gitignore").write_text("build/\n")
        (self.dev / "notes").write_text("a\n")
        self.publish("two\n", "Second")
        sh(self.mine, "pull", "-q")
        sh(self.mine, *allow, "submodule", "update", "-q", "--init")
        (sub / "part").write_text("new part")
        sh(sub, "commit", "-q", "-am", "New part")
        sh(self.dev / "sub", *allow, "pull", "-q", "origin", "main")
        self.publish("three\n", "Third")
        build = self.mine / "build"
        (build / "bin").mkdir(parents=True)
        (build / "CMakeCache.txt").write_text("")
        server, library, link = build / "bin/server", build / "bin/libx.so.1", build / "bin/libx.so"
        for file in server, library:
            file.write_bytes(b"\x7fELF old")
        server.chmod(0o755)
        link.symlink_to("libx.so.1")
        (build / "bin/data.o").write_bytes(b"\x7fELF object")
        (self.mine / "notes").write_text("mine\n")
        source = replace(eu.watched("Mine", str(self.mine), "github.com/a/b"), url=str(self.dev))
        with patch.object(eu, "BACKUPS", root / "backups"), patch.object(eu, "LAST", root / "last.json"):
            self.assertIsNone(eu.undoable("Mine"))
            eu.fetch(source)
            keep, _ = eu.update_engine(source, eu.new_commits(source)[0].id, (), True)
            self.assertEqual(sorted(p.name for p in (keep / "programs/build/bin").iterdir()), ["libx.so", "libx.so.1", "server"])
            # What the build does
            sh(self.mine, *allow, "submodule", "update", "-q")
            server.write_bytes(b"\x7fELF new")
            library.write_bytes(b"\x7fELF new")
            eu.built("Mine")
            self.assertTrue(eu.undoable("Mine")["test"])
            (self.mine / "code").write_text("edited since\n")
            self.assertEqual((self.mine / "sub/part").read_text(), "new part")
            ref = eu.undo("Mine")
            self.assertEqual([(self.mine / name).read_text() for name in ("code", "notes", "sub/part")], ["two\n", "mine\n", "old part"])
            self.assertEqual((server.read_bytes(), library.read_bytes(), link.is_symlink(), server.stat().st_mode & 0o777),
                             (b"\x7fELF old", b"\x7fELF old", True, 0o755))
            self.assertEqual(sh(self.mine, "status", "--porcelain"), "M notes")
            self.assertEqual(sh(self.mine, "show", ref + ":code"), "edited since")
            self.assertFalse((keep / "programs").exists())
            self.assertIsNone(eu.undoable("Mine"))
            with self.assertRaisesRegex(RuntimeError, "cannot be undone"):
                eu.undo("Mine")
            # Not after a pull by hand
            eu.update_engine(source, eu.new_commits(source)[0].id)
            sh(self.mine, "commit", "-q", "--allow-empty", "-m", "own")
            self.assertIsNone(eu.undoable("Mine"))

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

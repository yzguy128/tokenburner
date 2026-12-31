import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import engine_discover as discover  # noqa: E402


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.engine = self.root / "Pyroclast_TP_rows"
        self.engine.mkdir()
        (self.engine / ".git").mkdir()
        executable = self.engine / "target/release/pyroclast"
        executable.parent.mkdir(parents=True)
        executable.write_text("binary")
        self.executable = executable
        self.launcher = self.engine / "nemo-tp.sh"
        self.launcher.write_text("pyroclast serve --port 7878\n")
        self.command = ("./target/release/pyroclast", "serve", "--port", "7878")

    def find(self, host="127.0.0.1", listeners=None, marked=None, scripts=None):
        details = self.command, str(self.executable), str(self.engine)
        with patch.object(discover.engine_process, "listeners", return_value=listeners or {42: {7878}}), \
                patch.object(discover.engine_process, "process_table", return_value={42: (1, 0)}), \
                patch.object(discover.engine_process, "marked", return_value=marked if marked is not None else str(self.launcher)), \
                patch.object(discover.engine_process, "scripts", return_value=scripts or set()), \
                patch.object(discover, "process_details", return_value=details):
            return discover.discover(host, 7878, ("model",))

    def test_local_process_evidence_makes_a_setup_plan(self):
        found = self.find()
        self.assertEqual(found, discover.Discovery("Pyroclast", str(self.engine), str(self.launcher), ("model",)))
        self.assertTrue(found.ready)

    def test_remote_and_ambiguous_listeners_are_not_guessed(self):
        with patch.object(discover.engine_process, "listeners") as listeners:
            self.assertIsNone(discover.discover("example.com", 7878))
            listeners.assert_not_called()
        self.assertIsNone(self.find(listeners={42: {7878}, 43: {7878}}))

    def test_missing_or_conflicting_launcher_evidence_is_not_guessed(self):
        self.assertIsNone(self.find(marked=""))
        other = self.engine / "other.sh"
        other.write_text("other\n")
        self.assertIsNone(self.find(scripts={str(other)}))

    def test_launcher_outside_the_detected_folder_is_not_guessed(self):
        other = self.root / "unrelated.sh"
        other.write_text("other\n")
        self.assertIsNone(self.find(marked=str(other)))

    def test_only_loopback_hosts_are_local(self):
        self.assertTrue(discover.local("localhost"))
        self.assertTrue(discover.local("::1"))
        self.assertFalse(discover.local("192.0.2.1"))


if __name__ == "__main__":
    unittest.main()

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_release  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()

"""Offline verification of beginner setup guide presence."""
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class SetupDocsTests(unittest.TestCase):
    def test_wsl_guide_exists_and_has_terminal_boundaries(self):
        doc = (ROOT / "docs" / "windows_wsl_setup.md").read_text(encoding="utf-8")
        for token in ("wsl --install -d Ubuntu", "wsl --list --verbose", "sudo apt update", "source .venv/bin/activate", "python setup/check_environment.py", "python lessons/lesson_01/run_baseline.py"):
            with self.subTest(token=token):
                self.assertIn(token, doc)

if __name__ == "__main__":
    unittest.main()

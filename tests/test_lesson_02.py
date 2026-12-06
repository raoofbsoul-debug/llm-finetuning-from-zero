"""Offline structural checks for Lesson 2; requires no model weights."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "lessons/lesson_02/inspect_llm.py"
DOC = ROOT / "lessons/lesson_02/README.md"


class Lesson02Tests(unittest.TestCase):
    def test_script_parses(self):
        self.assertTrue(SCRIPT.is_file())
        ast.parse(SCRIPT.read_text(encoding="utf-8"))

    def test_lesson_contains_core_concepts(self):
        text = DOC.read_text(encoding="utf-8").lower()
        for term in ("token", "embedding", "q_proj", "k_proj", "v_proj",
                     "o_proj", "lora", "trainable", "exercise"):
            with self.subTest(term=term):
                self.assertIn(term, text)

    def test_script_exposes_cpu_mode(self):
        self.assertIn('"--cpu"', SCRIPT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

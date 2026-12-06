"""Offline regression tests for the beginner course: no model downloads."""
import ast
import sys
import tempfile
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from course_utils.tasks import FIELDS, POLICIES, parse_json_strict, score_json, prompt_completion, write_jsonl, read_jsonl
from lessons.lesson_04.prepare_data import build_a, build_b, split

class LaterLessonsTests(unittest.TestCase):
    def test_scripts_parse(self):
        scripts = list((ROOT/'lessons').rglob('*.py')) + list((ROOT/'course_utils').glob('*.py'))
        self.assertGreaterEqual(len(scripts), 10)
        for path in scripts:
            with self.subTest(path=path.name):
                ast.parse(path.read_text(encoding='utf-8'))

    def test_a_records_and_splits(self):
        rows = build_a()
        self.assertGreaterEqual(len(rows),100)
        self.assertEqual(len({r['input'] for r in rows}),len(rows))
        self.assertTrue(all(set(row['expected'])==set(FIELDS) for row in rows))
        with tempfile.TemporaryDirectory() as tmp:
            split(rows, Path(tmp))
            groups=[read_jsonl(Path(tmp)/f'{name}.jsonl') for name in ('train','validation','test')]
            self.assertEqual(sum(map(len,groups)),len(rows))
            self.assertEqual(sum(len({r['id'] for r in group}) for group in groups),len(rows))

    def test_b_synthetic_policies(self):
        rows=build_b()
        self.assertGreaterEqual(len(rows),80)
        self.assertTrue(all(r['topic'] in set(POLICIES)|{'unknown'} for r in rows))
        self.assertTrue(all('answer' in r for r in rows))

    def test_json_metrics(self):
        expected={'event_type':'meeting','date':'2027-01-14','time':'10:30','person':'Sara'}
        s='```json\n'+__import__('json').dumps(expected)+'\n```'
        m=score_json(s,expected)
        self.assertFalse(m['strict_json'])
        self.assertTrue(m['extractable_json'])
        self.assertTrue(m['exact_record'])
        self.assertEqual(m['correct_fields'],4)
        self.assertIsNone(parse_json_strict(s))

    def test_conversational_format(self):
        row=build_a()[0]
        sample=prompt_completion('a',row)
        self.assertEqual(sample['prompt'][0]['role'],'system')
        self.assertEqual(sample['completion'][0]['role'],'assistant')

    def test_documents(self):
        for i in range(3,11):
            with self.subTest(lesson=i):
                self.assertTrue((ROOT/f'lessons/lesson_{i:02d}/README.md').is_file())

if __name__=='__main__':unittest.main()

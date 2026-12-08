import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = None
        if (ROOT / 'notes_core.py').is_file():
            spec = importlib.util.spec_from_file_location('notes_core', ROOT / 'notes_core.py')
            cls.module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.module)

    def core(self):
        self.assertIsNotNone(self.module, 'Missing local notes contracts')
        return self.module

    def test_chunking_preserves_every_character(self):
        m = self.core()
        text = ('Обсудили важный вопрос.\n' * 1000) + 'КОНЕЦ'
        pieces = m.split_text(text, 240)
        self.assertEqual(''.join(pieces), text)
        self.assertTrue(all(len(p) <= 240 for p in pieces))

    def test_unsafe_output_paths_are_rejected(self):
        m = self.core()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            for name in ['../escape', 'C:/escape', 'a/b', 'a\\b', 'CON', 'a:stream', '.', 'trailing.']:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    m.new_run(Path(temp), name)

    def test_run_never_overwrites_notes(self):
        m = self.core()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            first = m.new_run(Path(temp), 'Обсуждение')
            (first / 'Заметки.md').write_text('USER NOTE', encoding='utf-8')
            second = m.new_run(Path(temp), 'Обсуждение')
            self.assertNotEqual(first, second)
            self.assertEqual((first / 'Заметки.md').read_text(encoding='utf-8'), 'USER NOTE')

    def test_generated_prose_requires_real_sources_and_exact_bounded_schema(self):
        # Free prose is now requested; the obsolete prose ban is replaced, not the ID/shape guard.
        m = self.core()
        valid = {'summary': [{'text': 'Сроки проекта не определены.', 'ids': [1, 3]}], 'notes': []}
        self.assertEqual(m.validate_note_part(valid, {1, 2, 3})['summary'][0]['ids'], [1, 3])
        invalid = [
            {'summary': [{'text': 'Сроки', 'ids': [99]}], 'notes': []},
            {'summary': [{'text': 'Сроки', 'ids': [True]}], 'notes': []},
            {'summary': [{'text': 'Сроки', 'ids': [1], 'command': 'run'}], 'notes': []},
            {'summary': [], 'notes': []},
            {'topics': []},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                m.validate_note_part(value, {1, 2, 3})

    def test_source_is_not_active_markdown(self):
        m = self.core()
        escaped = m.safe_text('<script>bad</script> [[secret]] [click](https://bad.test)')
        self.assertNotIn('<script>', escaped)
        self.assertNotIn('[[secret]]', escaped)
        self.assertNotIn('[click]', escaped)

    def test_transcript_and_notes_have_real_block_links(self):
        m = self.core()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            vault = Path(temp)
            run = m.new_run(vault, 'Тест')
            segments = [{'id': 1, 'text': 'Решение пока не принято.', 'start': 12.0, 'end': 14.5}]
            m.write_transcript(run, vault, segments, 'original.wav', 'f' * 64)
            from test_summary import draft
            notes = draft([1])
            notes['parts'][0]['summary'][0]['text'] = 'Вопрос остаётся открытым.'
            m.write_notes(run, vault, segments, notes, {'chunks': 1})
            transcript = (run / 'Расшифровка.md').read_text(encoding='utf-8')
            self.assertIn('^s1', transcript)
            self.assertIn('00:12', transcript)
            note = (run / 'Заметки.md').read_text(encoding='utf-8')
            self.assertIn('Расшифровка#^s1|', note)
            self.assertIn('Вопрос остаётся открытым.', note)
            self.assertIn('00:12', note)
            self.assertNotIn('Иван', note)

    def test_exclusive_write_preserves_existing_file(self):
        m = self.core()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            p = Path(temp) / 'note.md'
            m.write_new(p, 'original')
            with self.assertRaises(FileExistsError):
                m.write_new(p, 'new')
            self.assertEqual(p.read_text(encoding='utf-8'), 'original')

    def test_symlink_escape_rejected(self):
        m = self.core()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp, tempfile.TemporaryDirectory(dir=ROOT / 'tests') as outside:
            p = Path(temp) / 'Разговоры'
            try:
                p.symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest('OS denies symlink creation; parent traversal checks still executed')
            with self.assertRaises(ValueError):
                m.new_run(Path(temp), 'Тест')


if __name__ == '__main__':
    unittest.main()

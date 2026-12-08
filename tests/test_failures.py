import argparse
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meeting_notes as cli
import notes_core as core


class FailureContracts(unittest.TestCase):
    def test_text_snapshot_read_is_bounded_before_allocation(self):
        class Input:
            def open(self, mode):
                self.stream = io.BytesIO(b'123456789')
                self.requested = None
                original = self.stream.read
                def read(size=-1):
                    self.requested = size
                    return original(size)
                self.stream.read = read
                return self.stream
        source = Input()
        self.assertTrue(hasattr(cli, 'read_text_source'), 'Missing bounded text snapshot reader')
        with patch.object(cli, 'MAX_TEXT_BYTES', 8):
            with self.assertRaises(ValueError):
                cli.read_text_source(source)
        self.assertEqual(source.requested, 9)

    def test_input_character_limit_is_an_error_not_truncation(self):
        with self.assertRaises(ValueError):
            core.text_segments('Я' * (core.MAX_TEXT_CHARS + 1))
        for text in ['', '  \n']:
            with self.assertRaises(ValueError):
                core.text_segments(text)

    def test_text_segment_round_trip_including_blank_lines(self):
        text = 'Первая строка\r\n\r\n' + 'Слово ' * 100 + '\nКонец'
        self.assertEqual(''.join(s['text'] for s in core.text_segments(text)), text)

    def test_single_active_operation_lock_never_removed_by_rejected_caller(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            root = Path(temp)
            (root / 'state').mkdir()
            lock = root / 'state/activity.lock'
            lock.write_text('existing-owner', encoding='utf-8')
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'run') as run:
                self.assertEqual(cli.main(['text', 'unused.txt', '--device', 'cpu']), 1)
                run.assert_not_called()
            self.assertEqual(lock.read_text(encoding='utf-8'), 'existing-owner')

    def test_stale_or_wrong_generation_worker_response_rejected(self):
        class WrongWorker:
            pid, returncode = 456, None
            stderr = io.BytesIO(b'')
            def __init__(self, argv, **kwargs):
                self.job = Path(argv[-1]).parent
            def wait(self, timeout=None):
                (self.job / 'result.json').write_text(json.dumps({'id': 'old-generation', 'protocol': 1, 'status': 'ok'}))
                self.returncode = 0
            def poll(self):
                return self.returncode
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            with patch.object(cli, 'ROOT', Path(temp)), patch.object(cli.subprocess, 'Popen', WrongWorker):
                with self.assertRaisesRegex(RuntimeError, 'устаревший'):
                    cli.call_worker('notes', Path('unused'), 1, 1)
            self.assertFalse(list(Path(temp).glob('state/jobs/*/result.json')))

    def test_unselected_source_is_linked_not_silently_hidden(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            vault = Path(temp)
            run = core.new_run(vault, 'Тест')
            segments = core.text_segments('Первый вопрос\nВажное сомнение\n')
            core.write_transcript(run, vault, segments, 'test.txt', 'a' * 64)
            notes = {'version': 2, 'parts': [{'source_ids': [1, 2],
                'summary': [{'text': 'Обсуждали первый вопрос.', 'ids': [1]}], 'notes': []}]}
            core.write_notes(run, vault, segments, notes, {})
            index = (run / 'Заметки.md').read_text(encoding='utf-8')
            self.assertIn('Не процитированы в пересказе', index)
            self.assertIn('Расшифровка#^s2|', index)

    def test_disguised_playlist_not_accepted_as_wav(self):
        import av
        from local_inference import audio_batches
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            path = Path(temp) / 'malicious.wav'
            path.write_text('#EXTM3U\nhttp://127.0.0.1:1/private\n', encoding='utf-8')
            with self.assertRaises(av.error.InvalidDataError):
                list(audio_batches(path))


if __name__ == '__main__':
    unittest.main()

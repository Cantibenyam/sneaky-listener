"""Synthetic capture only: no test may open an actual input stream."""
import contextlib
import io
import json
import signal
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meeting_notes as cli
from test_summary import draft


class MicCLI(unittest.TestCase):
    def test_mic_is_an_available_mode_without_file_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            with patch.object(cli, 'ROOT', Path(temp)), patch.object(cli, 'run', return_value=0) as run:
                self.assertEqual(cli.main(['mic', '--device', 'cpu', '--title', 'Тест']), 0)
            self.assertEqual(run.call_args.args[0].mode, 'mic')
            self.assertIsNone(run.call_args.args[0].input)


class MicPipeline(unittest.TestCase):
    def setUp(self):
        import mic_mode
        self.m = mic_mode
        self.events = []
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        self.root = Path(self.temp.name)
        self.args = SimpleNamespace(title='Тест', threads=1, deadline=5, max_seconds=60, mic_index=None,
                                    asr_profile='small-cpu', device='cpu')
        self.output = io.StringIO()
        self.patches = [patch.object(cli, 'ROOT', self.root), patch.object(cli, 'VAULT', self.root / 'Vault'),
                        patch('local_inference.verify_assets', return_value={}),
                        contextlib.redirect_stdout(self.output), contextlib.redirect_stderr(self.output)]
        for p in self.patches:
            p.__enter__()
        events = self.events
        class Capture:
            name, rate = 'synthetic input', 16000
            stopped = False
            def __init__(self, index):
                self.frames = [b'\x01\x00' * 1600] * 163 + [b'\x01\x00' * 800]
            def start(self, receive):
                events.append('start')
                self.receive = receive
                self.receive(self.frames.pop(0))
            @property
            def active(self):
                if self.frames:
                    self.receive(self.frames.pop(0))
                else:
                    events.append('ctrl-c')
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                return True
            def stop(self):
                self.stopped = True
                events.append('stop')
        class Worker:
            pending = None
            metrics = {'test': True}
            def __init__(self, source, rate, threads, timeout, asr_profile='small-cpu'):
                events.append('loaded-once')
                self.calls = []
            def submit(self, start, count):
                events.append(('submit', start, count))
                self.pending = (start, count)
            def poll(self):
                if self.pending is None:
                    return None
                start, count = self.pending
                self.pending = None
                events.append(('processed', start, count))
                return {'segments': [{'text': 'Тестовая речь.\n', 'start': start / 16000,
                                      'end': (start + count) / 16000}], 'seconds': 0.001}
            def close(self):
                events.append('worker-closed')
        self.Capture, self.Worker = Capture, Worker

    def tearDown(self):
        for p in reversed(self.patches):
            p.__exit__(None, None, None)
        self.temp.cleanup()

    def notes(self, stage, source, threads, timeout):
        self.events.append('notes')
        self.assertEqual(stage, 'notes')
        self.assertIn('stop', self.events)
        self.assertIn('worker-closed', self.events)
        rows = json.loads(source.read_text(encoding='utf-8'))
        self.assertEqual(len(rows), 3)
        return {'notes': draft([s['id'] for s in rows]), 'metrics': {}}

    def run_pipeline(self, **kwargs):
        return self.m.run_mic(self.args, capture_factory=kwargs.get('capture', self.Capture),
                              worker_factory=kwargs.get('worker', self.Worker), notes_worker=kwargs.get('notes', self.notes))

    def run_path(self):
        return next((self.root / 'Vault/Разговоры').iterdir())

    def test_ctrl_c_drains_partial_then_notes_and_keeps_wav_live_transcript(self):
        original = signal.getsignal(signal.SIGINT)
        self.assertEqual(self.run_pipeline(), 0)
        self.assertIs(signal.getsignal(signal.SIGINT), original)
        path = self.run_path()
        with wave.open(str(path / 'Микрофон.wav')) as wav:
            self.assertEqual(wav.getnframes(), 163 * 1600 + 800)
        submits = [e for e in self.events if isinstance(e, tuple) and e[0] == 'submit']
        self.assertEqual([s[2] for s in submits], [128000, 128000, 5600])
        self.assertLess(self.events.index('stop'), self.events.index(submits[-1]))
        self.assertEqual(self.events.count('loaded-once'), 1)
        self.assertEqual(len((path / 'live.jsonl').read_text(encoding='utf-8').splitlines()), 3)
        self.assertTrue((path / 'Заметки.md').is_file())
        from test_summary import RECAP, DETAIL
        import notes_core
        note = (path / 'Заметки.md').read_text(encoding='utf-8')
        self.assertIn(RECAP, note)
        self.assertIn(notes_core.safe_text(DETAIL), note)
        self.assertFalse((path / 'НЕ ЗАВЕРШЕНО.md').exists())
        self.assertIn('[00:16', self.output.getvalue())

    def test_silence_has_no_notes(self):
        class Silence(self.Worker):
            def poll(self):
                value = super().poll()
                return dict(value, segments=[]) if value else None
        with self.assertRaisesRegex(ValueError, 'Речь не обнаружена'):
            self.run_pipeline(worker=Silence)
        self.assertNotIn('notes', self.events)
        self.assertTrue((self.run_path() / 'НЕ ЗАВЕРШЕНО.md').exists())

    def test_queue_overrun_is_explicit_partial_and_accepted_audio_is_drained(self):
        class Overrun(self.Capture):
            def start(self, receive):
                for _ in range(42):
                    receive(b'\x01\x00' * 1600)
        with self.assertRaisesRegex(RuntimeError, 'Переполнение capture queue'):
            self.run_pipeline(capture=Overrun)
        path = self.run_path()
        with wave.open(str(path / 'Микрофон.wav')) as wav:
            self.assertEqual(wav.getnframes(), 40 * 1600)
        self.assertTrue((path / 'Расшифровка.md').exists())
        self.assertFalse((path / 'Заметки.md').exists())

    def test_disconnect_and_close_error_remain_partial(self):
        class Disconnect(self.Capture):
            @property
            def active(self):
                return False
        class CloseError(self.Capture):
            def stop(self):
                super().stop()
                raise OSError('synthetic close failure')
        for capture in (Disconnect, CloseError):
            with self.subTest(capture=capture.__name__):
                with self.assertRaises(RuntimeError):
                    self.run_pipeline(capture=capture)
                self.assertNotIn('notes', self.events)
                self.assertIn('worker-closed', self.events)

    def test_second_ctrl_c_cancels_drain_and_preserves_recovery_files(self):
        class CancelDrain(self.Worker):
            def poll(self):
                if 'stop' in self_events:
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                return super().poll()
        self_events = self.events
        with self.assertRaises(KeyboardInterrupt):
            self.run_pipeline(worker=CancelDrain)
        self.assertNotIn('notes', self.events)
        self.assertIn('worker-closed', self.events)
        self.assertTrue((self.run_path() / 'Микрофон.wav').exists())
        self.assertTrue((self.run_path() / 'Ошибка.txt').exists())

    def test_ctrl_c_during_notes_cancels_without_complete_publication(self):
        def cancel(*args):
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        with self.assertRaises(KeyboardInterrupt):
            self.run_pipeline(notes=cancel)
        self.assertTrue((self.run_path() / 'segments.json').exists())
        self.assertFalse((self.run_path() / 'Заметки.md').exists())

    def test_invalid_generated_notes_leave_capture_partial(self):
        def invalid(stage, source, threads, timeout):
            rows = json.loads(source.read_text(encoding='utf-8'))
            value = draft([s['id'] for s in rows])
            value['parts'][0]['notes'][0]['ids'] = [99]
            return {'notes': value, 'metrics': {}}
        with self.assertRaises(ValueError):
            self.run_pipeline(notes=invalid)
        self.assertIn('worker-closed', self.events)
        self.assertTrue((self.run_path() / 'НЕ ЗАВЕРШЕНО.md').exists())
        self.assertFalse((self.run_path() / 'Заметки.md').exists())

    def test_missing_assets_fail_before_capture_factory(self):
        with patch('local_inference.verify_assets', side_effect=ValueError('Missing/corrupt local asset')):
            with patch.object(self, 'Capture') as factory:
                with self.assertRaisesRegex(ValueError, 'Missing/corrupt'):
                    self.run_pipeline()
                factory.assert_not_called()

    def test_native_44100_pcm_resamples_including_final_partial(self):
        import numpy as np
        samples = (np.sin(np.arange(44100) * (2 * np.pi * 440 / 44100)) * 1000).astype('<i2')
        output = self.m.resample_pcm(samples.tobytes(), 44100)
        self.assertEqual(output.dtype, np.float32)
        self.assertEqual(len(output), 16000)
        self.assertTrue(np.isfinite(output).all())
        self.assertGreater(float(np.max(output)), 0.01)
        self.assertEqual(len(self.m.resample_pcm(samples[:11025].tobytes(), 44100)), 4000)

    def test_live_asr_lag_stops_recording_and_drains_without_discard(self):
        class Long(self.Capture):
            def __init__(self, index):
                self.frames = [b'\x01\x00' * 1600] * 400
        class Slow(self.Worker):
            def poll(self):
                return super().poll() if 'stop' in self_events else None
        self_events = self.events
        with self.assertRaisesRegex(RuntimeError, 'ASR отстаёт'):
            self.run_pipeline(capture=Long, worker=Slow)
        self.assertTrue((self.run_path() / 'Расшифровка.md').exists())
        self.assertNotIn('notes', self.events)

    def test_worker_error_while_recording_preserves_already_admitted_blocks(self):
        class Broken(self.Worker):
            def poll(self):
                if self.pending is not None:
                    raise RuntimeError('synthetic worker crash')
                return None
        with self.assertRaisesRegex(RuntimeError, 'synthetic worker crash'):
            self.run_pipeline(worker=Broken)
        with wave.open(str(self.run_path() / 'Микрофон.wav')) as wav:
            # One queued callback block arrives after the first full chunk is submitted.
            self.assertEqual(wav.getnframes(), 81 * 1600)
        self.assertIn('stop', self.events)
        self.assertNotIn('notes', self.events)

    def test_duration_limit_stops_without_ctrl_c(self):
        self.args.max_seconds = 1
        def notes(stage, source, threads, timeout):
            return {'notes': draft([1]), 'metrics': {}}
        self.assertEqual(self.run_pipeline(notes=notes), 0)
        with wave.open(str(self.run_path() / 'Микрофон.wav')) as wav:
            self.assertEqual(wav.getnframes(), 16000)
        self.assertNotIn('ctrl-c', self.events)


class MicWorkerContracts(unittest.TestCase):
    def test_real_input_adapter_queries_native_format_without_activation(self):
        import mic_mode as m
        sd = SimpleNamespace(default=SimpleNamespace(device=[3, 9]),
                             query_devices=lambda *args: {'name': 'Microphone', 'default_samplerate': 48000},
                             PortAudioError=RuntimeError)
        from unittest.mock import Mock
        sd.check_input_settings = Mock()
        sd.RawInputStream = Mock(side_effect=AssertionError('Hardware activation forbidden in tests'))
        with patch.dict(sys.modules, {'sounddevice': sd}):
            mic = m.Microphone()
        self.assertEqual(mic.index, 3)
        self.assertEqual(mic.rate, 48000)
        sd.check_input_settings.assert_called_once_with(device=3, channels=1, dtype='int16', samplerate=48000)
        sd.RawInputStream.assert_not_called()

    def test_input_hardware_absent_is_explicit(self):
        import mic_mode as m
        with patch.dict(sys.modules, {'sounddevice': SimpleNamespace(default=SimpleNamespace(device=[-1, -1]))}):
            with self.assertRaisesRegex(ValueError, 'Нет default input'):
                m.Microphone()

    def test_digital_silence_does_not_call_asr_decoder(self):
        import mic_mode as m
        from unittest.mock import Mock
        adapter = m.ResidentASR.__new__(m.ResidentASR)
        adapter.model = Mock()
        self.assertEqual(adapter.transcribe(b'\0' * 32000, 16000, 0), [])
        adapter.model.transcribe.assert_not_called()

    def worker(self, root):
        import mic_mode as m
        from unittest.mock import Mock
        worker = m.MicWorker.__new__(m.MicWorker)
        worker.job = root
        worker.process = Mock()
        worker.process.poll.return_value = None
        worker.seq, worker.pending, worker.timeout = 1, (0, 128000, 0), 5
        return worker

    def test_wrong_generation_sequence_oversized_and_timeout_rejected(self):
        import mic_mode as m
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            path = Path(temp)
            w = self.worker(path)
            output = path / 'output.json'
            for value in ({'protocol': 1, 'id': 'old', 'seq': 1},
                          {'protocol': 1, 'id': path.name, 'seq': 0}):
                output.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    w.poll()
            output.write_bytes(b'123456789')
            with self.assertRaisesRegex(ValueError, 'Слишком большое'):
                m.read_message(output, maximum=8)
            output.write_text('{')
            with self.assertRaises(json.JSONDecodeError):
                w.poll()
            output.unlink()
            with self.assertRaisesRegex(TimeoutError, 'Deadline одного'):
                w.poll()
            w.process.poll.return_value = 1
            with self.assertRaisesRegex(RuntimeError, 'exit='):
                w.poll()

    def test_cleanup_removes_partial_ipc_files_is_idempotent_and_restores_handler(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            path = Path(temp)
            worker = self.worker(path)
            worker.reader, worker.log_bytes, worker.log_error = None, 0, None
            worker.process.poll.return_value = 0
            worker.process.returncode = 0
            (path / 'output.tmp').write_text('partial private transcript')
            (path / 'config.json').write_text('{}')
            original = signal.getsignal(signal.SIGINT)
            worker.close()
            worker.close()
            self.assertIs(signal.getsignal(signal.SIGINT), original)
            self.assertEqual(sorted(p.name for p in path.iterdir()), ['status.json'])
            worker.process.kill.assert_not_called()

    def test_worker_uses_ctrl_c_isolated_process_and_confirms_exit_on_load_timeout(self):
        import mic_mode as m
        import subprocess
        from unittest.mock import Mock
        process = Mock()
        process.stderr = io.BytesIO(b'fake worker diagnostics')
        process.poll.return_value = None
        process.returncode = -9
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            with patch.object(cli, 'ROOT', Path(temp)), patch.object(m.subprocess, 'Popen', return_value=process) as launch:
                with self.assertRaises(TimeoutError):
                    m.MicWorker(Path('unused.wav'), 16000, 1, 0)
            flags = launch.call_args.kwargs['creationflags']
            self.assertTrue(flags & subprocess.CREATE_NEW_PROCESS_GROUP)
            self.assertTrue(flags & subprocess.CREATE_NO_WINDOW)
            process.kill.assert_called_once()
            process.wait.assert_called_once_with(timeout=15)
            self.assertFalse(list(Path(temp).glob('state/jobs/*/config.json')))


if __name__ == '__main__':
    unittest.main()

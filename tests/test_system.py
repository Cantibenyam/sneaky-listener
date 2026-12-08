"""Synthetic-only loopback contracts. No real stream or speaker playback is allowed."""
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
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meeting_notes as cli
from test_summary import draft


class SystemCLI(unittest.TestCase):
    def test_system_mode_and_explicit_output_index_without_file(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            with patch.object(cli, 'ROOT', Path(temp)), patch.object(cli, 'run', return_value=0) as run:
                try:
                    result = cli.main(['system', '--device', 'cpu', '--output-index', '9', '--consent-system-audio'])
                except SystemExit as error:
                    self.fail(f'system/output CLI contract is missing: parser exit {error.code}')
        self.assertEqual(result, 0)
        args = run.call_args.args[0]
        self.assertEqual((args.mode, args.output_index, args.input), ('system', 9, None))
        self.assertTrue(args.consent_system_audio)

    def test_output_listing_dispatch_skips_models_and_capture(self):
        args = SimpleNamespace(mode='system', list_outputs=True)
        with patch('system_audio.output_devices', return_value=0) as listing, patch('system_audio.run_system') as capture:
            self.assertEqual(cli.run(args), 0)
        listing.assert_called_once()
        capture.assert_not_called()

    def test_system_flags_do_not_cross_into_mic_and_files(self):
        for argv in (['mic', '--output-index', '9'], ['audio', 'example.wav', '--list-outputs'],
                     ['system', '--mic-index', '4'], ['system', 'example.wav']):
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli.main(argv + ['--device', 'cpu'])
                self.assertEqual(error.exception.code, 2)


class SystemMenu(unittest.TestCase):
    def menu(self, answers):
        import launch_menu
        with patch('builtins.input', side_effect=answers), contextlib.redirect_stdout(io.StringIO()) as output:
            argv = launch_menu.configure()
        return argv, output.getvalue()

    def test_option_five_maps_output_index_and_explicit_consent(self):
        argv, text = self.menu(['5', 'Встреча', '', '9', '120', '2', '600', 'да'])
        self.assertEqual(argv, ['system', '--asr-profile', 'gigaam-v4-gpu', '--device', 'cuda', '--title', 'Встреча', '--output-index', '9',
                                '--max-seconds', '120', '--threads', '2', '--deadline', '600', '--consent-system-audio'])
        self.assertIn('ВЕСЬ звук', text)
        self.assertIn('НЕ изоляция', text)
        self.assertIn('микрофон не открывается', text)

    def test_default_no_and_eof_do_not_even_enumerate(self):
        for confirmation in ('', 'n', EOFError(), KeyboardInterrupt()):
            with self.subTest(confirmation=type(confirmation).__name__), patch('system_audio.runtime') as runtime:
                argv, _ = self.menu(['5', '', '', '', '', '', '', confirmation])
                self.assertIsNone(argv)
                runtime.assert_not_called()

    def test_output_listing_returns_to_menu(self):
        with patch('system_audio.output_devices', return_value=0) as listing:
            argv, _ = self.menu(['6', '0'])
        self.assertIsNone(argv)
        listing.assert_called_once_with()


class SystemAdapter(unittest.TestCase):
    def setUp(self):
        import system_audio
        self.s = system_audio
        self.devices = [dict(index=4, hostApi=2, name='Microphone', maxInputChannels=1, maxOutputChannels=0,
                             isLoopbackDevice=False, defaultSampleRate=48000),
                        dict(index=9, hostApi=2, name='Speakers', maxInputChannels=0, maxOutputChannels=2,
                             isLoopbackDevice=False, defaultSampleRate=48000),
                        dict(index=12, hostApi=2, name='Speakers [Loopback]', maxInputChannels=2, maxOutputChannels=0,
                             isLoopbackDevice=True, defaultSampleRate=48000)]
        self.ctx = Mock()
        self.ctx.get_host_api_info_by_type.return_value = dict(index=2, defaultInputDevice=4, defaultOutputDevice=9)
        self.ctx.get_device_info_generator.side_effect = lambda: iter(self.devices)
        self.ctx.is_format_supported.return_value = True
        self.pa = SimpleNamespace(PyAudio=Mock(return_value=self.ctx), paWASAPI=13, paInt16=8,
                                  paContinue=0, paComplete=1, paAbort=2)
        self.patcher = patch.object(self.s, 'runtime', return_value=self.pa)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_default_is_render_not_capture_default_and_preflight_terminates(self):
        capture = self.s.SystemAudio()
        self.assertEqual((capture.index, capture.rate, capture.channels), (9, 48000, 2))
        self.assertIsNone(capture.context)
        self.ctx.open.assert_not_called()
        self.ctx.terminate.assert_called_once()
        self.ctx.is_format_supported.assert_called_once_with(48000, input_device=12, input_channels=2, input_format=8)

    def test_storage_failure_after_query_preflight_has_no_retained_context(self):
        import mic_mode
        args = SimpleNamespace(title='Тест', threads=1, deadline=5, max_seconds=1,
                               output_index=None, consent_system_audio=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            with patch.object(cli, 'ROOT', Path(temp)), patch.object(cli, 'VAULT', Path(temp) / 'Vault'):
                with patch('local_inference.verify_assets', return_value={}), contextlib.redirect_stdout(io.StringIO()):
                    with patch.object(mic_mode.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
                        with self.assertRaisesRegex(ValueError, 'Недостаточно места'):
                            self.s.run_system(args)
                    with patch.object(mic_mode, 'new_run', side_effect=OSError('synthetic mkdir denied')):
                        with self.assertRaisesRegex(OSError, 'mkdir denied'):
                            self.s.run_system(args)
        self.assertEqual(self.ctx.terminate.call_count, 2)
        self.ctx.open.assert_not_called()

    def test_list_only_renders_and_does_not_open_stream(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(self.s.output_devices(), 0)
        self.assertIn('9: Speakers', output.getvalue())
        self.assertIn('[default WASAPI output]', output.getvalue())
        self.assertNotIn('4: Microphone', output.getvalue())
        self.assertNotIn('12:', output.getvalue())
        self.ctx.open.assert_not_called()
        self.ctx.terminate.assert_called_once()

    def test_mic_loopback_invalid_and_negative_indices_rejected_with_cleanup(self):
        for index in (4, 12, -1, 999):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, 'output-index'):
                self.s.SystemAudio(index)
        self.assertEqual(self.ctx.terminate.call_count, 4)
        self.ctx.open.assert_not_called()

    def test_no_wasapi_or_no_default_output_fails_closed(self):
        self.ctx.get_host_api_info_by_type.side_effect = OSError('synthetic unavailable')
        with self.assertRaisesRegex(ValueError, 'WASAPI недоступен'):
            self.s.SystemAudio()
        self.ctx.get_host_api_info_by_type.side_effect = None
        self.ctx.get_host_api_info_by_type.return_value = dict(index=2, defaultInputDevice=4, defaultOutputDevice=-1)
        with self.assertRaisesRegex(ValueError, 'output-index'):
            self.s.SystemAudio()
        self.ctx.open.assert_not_called()
        self.assertEqual(self.ctx.terminate.call_count, 2)

    def test_ambiguous_missing_or_substring_only_loopback_rejected(self):
        for name in ('Other Speakers [Loopback]', 'Speakers extra [Loopback]'):
            self.devices[2]['name'] = name
            with self.assertRaisesRegex(ValueError, 'однозначного'):
                self.s.SystemAudio()
        self.devices[2]['name'] = 'Speakers [Loopback]'
        self.devices.append(dict(self.devices[2], index=13))
        with self.assertRaisesRegex(ValueError, 'однозначного'):
            self.s.SystemAudio()
        self.ctx.open.assert_not_called()

    def test_preflight_format_failure_terminates_without_open(self):
        self.ctx.is_format_supported.side_effect = ValueError('synthetic PCM unsupported')
        with self.assertRaises(ValueError):
            self.s.SystemAudio()
        self.ctx.terminate.assert_called_once()
        self.ctx.open.assert_not_called()

    def test_start_revalidates_identity_and_closes_on_partial_start_failure(self):
        capture = self.s.SystemAudio()
        self.ctx.open.return_value.start_stream.side_effect = OSError('synthetic start failure')
        with self.assertRaisesRegex(OSError, 'synthetic start'):
            capture.start(Mock())
        self.ctx.open.return_value.close.assert_called_once()
        self.assertIsNone(capture.context)
        self.assertIsNone(capture.stream)
        self.assertEqual(self.ctx.terminate.call_count, 2)
        kwargs = self.ctx.open.call_args.kwargs
        self.assertEqual((kwargs['input'], kwargs['output'], kwargs['start'], kwargs['input_device_index']),
                         (True, False, False, 12))
        capture.stop()  # idempotent
        self.assertEqual(self.ctx.terminate.call_count, 2)

    def test_open_failure_and_changed_endpoint_cleanup(self):
        capture = self.s.SystemAudio()
        self.ctx.open.side_effect = OSError('synthetic open failure')
        with self.assertRaises(OSError):
            capture.start(Mock())
        self.assertIsNone(capture.context)
        self.ctx.open.reset_mock()
        self.devices[1]['name'] = 'Changed'
        with self.assertRaises(ValueError):
            capture.start(Mock())
        self.ctx.open.assert_not_called()
        self.assertIsNone(capture.context)

    def test_native_callback_validates_and_reports_status_and_bad_blocks(self):
        import numpy as np
        capture = self.s.SystemAudio()
        receive = Mock(return_value=True)
        capture.start(receive)
        callback = self.ctx.open.call_args.kwargs['stream_callback']
        stereo = np.array([[1000, 3000], [-32768, -32768]], dtype='<i2').tobytes()
        self.assertEqual(callback(stereo, 2, {}, 0), (None, 0))
        self.assertEqual(receive.call_args.args, (np.array([2000, -32768], dtype='<i2').tobytes(), None))
        callback(stereo, 2, {}, 2)
        self.assertIn('status=2', receive.call_args.args[1])
        self.assertEqual(callback(stereo, 48001, {}, 0), (None, 2))
        self.assertEqual(receive.call_args.args[0], b'')
        self.assertIn('WASAPI PCM16 block', capture.error)
        capture.stop()

    def test_close_and_stop_errors_are_not_swallowed_and_context_is_terminated(self):
        capture = self.s.SystemAudio()
        capture.start(Mock())
        self.ctx.open.return_value.stop_stream.side_effect = OSError('synthetic stop failure')
        with self.assertRaisesRegex(OSError, 'stop failure'):
            capture.stop()
        self.ctx.open.return_value.close.assert_called_once()
        self.assertIsNone(capture.context)


class Conversion(unittest.TestCase):
    def test_stereo_and_eight_channels_mean_without_int16_overflow(self):
        import numpy as np
        from system_audio import mono_pcm16
        data = np.array([[32767, 32767], [-32768, -32768], [3000, -1000], [0, 2000], [-2000, 0]], dtype='<i2')
        got = np.frombuffer(mono_pcm16(data.tobytes(), 5, 2, 48000), dtype='<i2')
        np.testing.assert_array_equal(got, [32767, -32768, 1000, 1000, -1000])
        eight = np.array([[32767] * 8, [-32768] * 8, [8000] + [0] * 7], dtype='<i2')
        np.testing.assert_array_equal(np.frombuffer(mono_pcm16(eight.tobytes(), 3, 8, 48000), dtype='<i2'),
                                      [32767, -32768, 1000])

    def test_bad_dimensions_and_oversized_data_rejected_before_conversion(self):
        from system_audio import mono_pcm16
        for data, frames, channels, rate in ((b'\0', 1, 2, 48000), (b'', 0, 2, 48000),
                                            (b'', 1, 9, 48000), (b'', 1, 2, 999999),
                                            (b'', 4801, 2, 48000), (None, 1, 2, 48000)):
            with self.subTest(frames=frames, channels=channels, rate=rate), self.assertRaises(ValueError):
                mono_pcm16(data, frames, channels, rate)

    def test_missing_import_or_wrong_version_fails_without_fallback(self):
        import system_audio as s
        with patch.object(s, 'version', return_value=s.VERSION), patch.dict(sys.modules, {'pyaudiowpatch': None}):
            with self.assertRaisesRegex(ValueError, 'runtime недоступен'):
                s.runtime()
        with patch.object(s, 'version', return_value='0'):
            with self.assertRaisesRegex(ValueError, 'закреплённый'):
                s.runtime()


import test_mic

class SystemPipeline(unittest.TestCase):
    tearDown = test_mic.MicPipeline.tearDown
    run_path = test_mic.MicPipeline.run_path
    notes = test_mic.MicPipeline.notes

    def setUp(self):
        test_mic.MicPipeline.setUp(self)
        import system_audio
        self.s = system_audio
        self.args.output_index, self.args.consent_system_audio = 9, True
        self.Capture.identity = dict(output_index=9, output_name='synthetic output', native_channels=2)

    def run_pipeline(self, **kwargs):
        return self.s.run_system(self.args, capture_factory=kwargs.get('capture', self.Capture),
                                 worker_factory=kwargs.get('worker', self.Worker), notes_worker=kwargs.get('notes', self.notes))

    def test_capture_complete_wav_live_and_system_identity(self):
        self.assertEqual(self.run_pipeline(), 0)
        path = self.run_path()
        with wave.open(str(path / 'Компьютер.wav')) as wav:
            self.assertEqual(wav.getnframes(), 163 * 1600 + 800)
        self.assertFalse((path / 'Микрофон.wav').exists())
        metrics = json.loads((path / 'run.json').read_text(encoding='utf-8'))
        self.assertEqual(metrics['source_mode'], 'system')
        self.assertEqual(metrics['source_identity']['output_index'], 9)
        self.assertEqual(json.loads((path / 'capture.json').read_text(encoding='utf-8'))['source_mode'], 'system')
        self.assertFalse((path / 'НЕ ЗАВЕРШЕНО.md').exists())
        self.assertEqual(len((path / 'live.jsonl').read_text(encoding='utf-8').splitlines()), 3)
        from test_summary import RECAP, DETAIL
        import notes_core
        note = (path / 'Заметки.md').read_text(encoding='utf-8')
        self.assertIn(RECAP, note)
        self.assertIn(notes_core.safe_text(DETAIL), note)

    def test_slow_asr_spools_past_32s_then_drains_every_sample(self):
        class Long(self.Capture):
            def __init__(self, index):
                self.frames = [b'\x01\x00' * 1600] * 700
        events = self.events
        class Slow(self.Worker):
            def poll(self):
                return super().poll() if 'stop' in events else None
        def notes(stage, source, threads, timeout):
            rows = json.loads(source.read_text(encoding='utf-8'))
            self.assertEqual(len(rows), 9)
            return {'notes': draft([s['id'] for s in rows]), 'metrics': {}}
        self.args.max_seconds = 120
        self.assertEqual(self.run_pipeline(capture=Long, worker=Slow, notes=notes), 0)
        with wave.open(str(self.run_path() / 'Компьютер.wav')) as wav:
            self.assertEqual(wav.getnframes(), 700 * 1600)
        self.assertIn('ASR отстаёт: аудио сохраняется', self.output.getvalue())
        self.assertEqual(self.events.count('loaded-once'), 1)

    def test_missing_consent_fails_before_models_storage_or_device_queries(self):
        self.args.consent_system_audio = False
        with patch.object(self, 'Capture') as capture, patch('local_inference.verify_assets') as assets:
            with self.assertRaisesRegex(ValueError, 'consent-system-audio'):
                self.run_pipeline()
        capture.assert_not_called()
        assets.assert_not_called()
        self.assertFalse((self.root / 'Vault').exists())

    def test_disk_and_device_preflight_fail_before_activation(self):
        with patch.object(self.m.shutil, 'disk_usage', return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, 'Недостаточно места'):
                self.run_pipeline()
        self.assertNotIn('start', self.events)
        with patch.object(self, 'Capture', side_effect=ValueError('synthetic device preflight')):
            with self.assertRaisesRegex(ValueError, 'device preflight'):
                self.run_pipeline()
        self.assertNotIn('start', self.events)

    def test_model_load_failure_does_not_start_capture(self):
        class Broken(self.Worker):
            def __init__(self, *args, **kwargs):
                raise RuntimeError('synthetic ASR load failure')
        with self.assertRaisesRegex(RuntimeError, 'ASR load failure'):
            self.run_pipeline(worker=Broken)
        self.assertNotIn('start', self.events)
        self.assertTrue((self.run_path() / 'НЕ ЗАВЕРШЕНО.md').exists())

    def test_overrun_partial_preserves_admitted_output_without_notes(self):
        class Overrun(self.Capture):
            def start(self, receive):
                for _ in range(42):
                    receive(b'\x01\x00' * 1600)
        with self.assertRaisesRegex(RuntimeError, 'Переполнение capture queue'):
            self.run_pipeline(capture=Overrun)
        with wave.open(str(self.run_path() / 'Компьютер.wav')) as wav:
            self.assertEqual(wav.getnframes(), 40 * 1600)
        self.assertTrue((self.run_path() / 'Расшифровка.md').exists())
        self.assertNotIn('notes', self.events)

    test_disconnect_and_close_error_remain_partial = test_mic.MicPipeline.test_disconnect_and_close_error_remain_partial
    test_ctrl_c_during_notes_cancels_without_complete_publication = test_mic.MicPipeline.test_ctrl_c_during_notes_cancels_without_complete_publication
    test_missing_assets_fail_before_capture_factory = test_mic.MicPipeline.test_missing_assets_fail_before_capture_factory
    test_silence_has_no_notes = test_mic.MicPipeline.test_silence_has_no_notes
    test_invalid_generated_notes_leave_capture_partial = test_mic.MicPipeline.test_invalid_generated_notes_leave_capture_partial

    def test_duration_limit_is_explicit_and_samples_are_not_lost(self):
        self.args.max_seconds = 1
        def notes(*args):
            return {'notes': draft([1]), 'metrics': {}}
        self.assertEqual(self.run_pipeline(notes=notes), 0)
        with wave.open(str(self.run_path() / 'Компьютер.wav')) as wav:
            self.assertEqual(wav.getnframes(), 16000)
        self.assertNotIn('ctrl-c', self.events)
        self.assertIn('Достигнут явный предел', self.output.getvalue())

    def test_wav_byte_limit_is_enforced_before_capture_admission(self):
        def notes(*args):
            return {'notes': draft([1]), 'metrics': {}}
        with patch.object(self.m, 'MAX_AUDIO_BYTES', 64):
            self.assertEqual(self.run_pipeline(notes=notes), 0)
        path = self.run_path() / 'Компьютер.wav'
        self.assertEqual(path.stat().st_size, 64)
        with wave.open(str(path)) as wav:
            self.assertEqual(wav.getnframes(), 10)
        self.assertIn('Достигнут явный предел', self.output.getvalue())

    def test_capture_status_stops_partial_instead_of_silent_success(self):
        class Status(self.Capture):
            def start(self, receive):
                receive(b'\x01\x00' * 1600, 'synthetic WASAPI overflow')
        with self.assertRaisesRegex(RuntimeError, 'WASAPI overflow'):
            self.run_pipeline(capture=Status)
        self.assertNotIn('notes', self.events)
        self.assertTrue((self.run_path() / 'НЕ ЗАВЕРШЕНО.md').exists())

    def test_character_and_segment_limits_do_not_publish_notes(self):
        # Both limits are exercised independently via the actual common controller.
        for constant, maximum in (('MAX_TEXT_CHARS', 4), ('MAX_SEGMENTS', 1)):
            with self.subTest(constant=constant), patch.object(self.m, constant, maximum):
                with self.assertRaisesRegex(ValueError, 'предел расшифровки'):
                    self.run_pipeline()
        self.assertNotIn('notes', self.events)

    def test_worker_rejects_wrong_source_mode_before_model_loading(self):
        from mic_mode import publish, worker
        job = self.root / 'state/jobs/test-generation'
        job.mkdir(parents=True)
        source = self.root / 'Vault/Микрофон.wav'
        publish(job / 'config.json', dict(protocol=1, id=job.name, source=str(source), source_mode='system',
                                          rate=16000, threads=1))
        with patch('local_inference.offline_environment'), patch.object(self.m, 'ResidentASR') as model:
            with self.assertRaisesRegex(ValueError, 'источник capture worker'):
                worker(job)
        model.assert_not_called()

    def test_cancel_and_worker_crash_keep_partial_output(self):
        events = self.events
        class Cancel(self.Worker):
            def poll(self):
                if 'stop' in events:
                    signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
                return super().poll()
        with self.assertRaises(KeyboardInterrupt):
            self.run_pipeline(worker=Cancel)
        self.assertTrue((self.run_path() / 'Компьютер.wav').exists())
        self.assertTrue((self.run_path() / 'НЕ ЗАВЕРШЕНО.md').exists())
        self.assertNotIn('notes', events)

    def test_worker_crash_during_capture_keeps_admitted_blocks(self):
        class Broken(self.Worker):
            def poll(self):
                if self.pending:
                    raise RuntimeError('synthetic worker crash')
        with self.assertRaisesRegex(RuntimeError, 'worker crash'):
            self.run_pipeline(worker=Broken)
        with wave.open(str(self.run_path() / 'Компьютер.wav')) as wav:
            self.assertEqual(wav.getnframes(), 81 * 1600)
        self.assertIn('worker-closed', self.events)
        self.assertNotIn('notes', self.events)

    def test_drain_deadline_preserves_wav_and_no_complete(self):
        # Controlled monotonic clock: no wall-clock wait and no fabricated successful timeout.
        actual = self.m.time.monotonic
        events = self.events
        class Hung(self.Worker):
            def poll(self):
                return None
        clock_calls = [0]
        def clock():
            if 'stop' in events:
                clock_calls[0] += 1
                return actual() + clock_calls[0] * 10
            return actual()
        with patch.object(self.m.time, 'monotonic', side_effect=clock):
            with self.assertRaisesRegex(TimeoutError, 'Deadline после остановки'):
                self.run_pipeline(worker=Hung)
        self.assertTrue((self.run_path() / 'Компьютер.wav').exists())
        self.assertNotIn('notes', self.events)


if __name__ == '__main__':
    unittest.main()

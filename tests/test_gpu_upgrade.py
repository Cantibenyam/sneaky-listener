"""Deterministic profile/worker tests. Never activate audio hardware or fetch assets."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meeting_notes as cli


class ProfileCLI(unittest.TestCase):
    def parsed(self, argv):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            with patch.object(cli, 'ROOT', Path(tmp)), patch.object(cli, 'run', return_value=0) as run:
                with contextlib.redirect_stderr(io.StringIO()):
                    try:
                        self.assertEqual(cli.main(argv), 0)
                    except SystemExit as error:
                        self.fail(f'Profile CLI rejected admitted request (exit {error.code})')
                return run.call_args.args[0]

    def test_audio_default_is_requested_gigaam_gpu_trial(self):
        args = self.parsed(['audio', 'synthetic.wav'])
        self.assertEqual((args.asr_profile, args.device), ('gigaam-v4-gpu', 'cuda'))

    def test_capture_defaults_are_gpu_without_opening_capture(self):
        for mode in ('mic', 'system'):
            args = self.parsed([mode])
            self.assertEqual((args.asr_profile, args.device), ('gigaam-v4-gpu', 'cuda'))

    def test_old_explicit_cpu_workflow_stays_small(self):
        args = self.parsed(['audio', 'synthetic.wav', '--device', 'cpu'])
        self.assertEqual(args.asr_profile, 'small-cpu')
        args = self.parsed(['audio', 'synthetic.wav', '--asr-profile', 'small-cpu'])
        self.assertEqual(args.device, 'cpu')

    def test_text_remains_cpu_without_asr(self):
        args = self.parsed(['text', 'example.txt'])
        self.assertEqual((args.device, args.asr_profile), ('cpu', None))

    def test_incompatible_explicit_device_is_not_overridden(self):
        for extra in (['--device', 'cpu', '--asr-profile', 'large-v3-gpu'],
                      ['--device', 'cuda', '--asr-profile', 'small-cpu']):
            with patch.object(cli, 'run') as run, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    cli.main(['audio', 'unused.wav', *extra])
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()
        with patch.object(cli, 'run') as run, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli.main(['text', 'unused.txt', '--device', 'cuda'])
            run.assert_not_called()


class AdapterContracts(unittest.TestCase):
    def load(self, profile, *, actual_device=None, actual_compute=None, supported=None, failure=None):
        import asr_profiles as p
        import numpy  # keep real native module outside patch.dict's temporary sys.modules snapshot
        config = p.profile_config(profile)
        native = SimpleNamespace(device=actual_device or config['device'],
                                 compute_type=actual_compute or ('int8_float32' if profile == 'small-cpu' else 'int8_float16'),
                                 device_index=[0], unload_model=Mock())
        model = SimpleNamespace(model=native, encode=Mock())
        factory = Mock(return_value=model, side_effect=failure)
        ct2 = SimpleNamespace(get_supported_compute_types=Mock(return_value=supported if supported is not None else {config['compute_type']}))
        ort = SimpleNamespace(disable_telemetry_events=Mock())
        with patch.dict(sys.modules, {'ctranslate2': ct2, 'onnxruntime': ort,
                                      'faster_whisper': SimpleNamespace(WhisperModel=factory)}):
            with patch('local_inference.verify_assets', return_value={'model': 'verified'}) as verify:
                with patch.object(p, 'prepare_gpu_runtime', return_value={'dll': 'verified'}) as dll:
                    value = p.load_asr(2, profile)
        return value, factory, ct2, dll, verify, model

    def test_gpu_explicit_configuration_supported_and_actual_match(self):
        (model, metrics), factory, ct2, dll, verify, _ = self.load('large-v3-gpu')
        self.assertEqual(factory.call_args.kwargs, dict(device='cuda', device_index=0, compute_type='int8_float16',
                         cpu_threads=2, num_workers=1, local_files_only=True))
        self.assertTrue(factory.call_args.args[0].endswith('whisper-large-v3'))
        self.assertEqual(metrics['beam_size'], 5)
        self.assertEqual(metrics['model_revision'], 'edaa852ec7e145841d8ffdb056a99866b5f0a478')
        self.assertEqual(metrics['model_sha256'], '69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1')
        self.assertFalse(metrics['fallback'])
        ct2.get_supported_compute_types.assert_called_once_with('cuda', 0)
        verify.assert_called_once_with('whisper-large-v3')
        dll.assert_called_once()
        self.assertEqual(model.encode.call_args.args[0].shape, (128, 3000))

    def test_cpu_retains_original_small_int8_beam3_without_gpu_runtime(self):
        (_, metrics), factory, ct2, dll, verify, model = self.load('small-cpu')
        self.assertEqual(factory.call_args.kwargs['device'], 'cpu')
        self.assertEqual(factory.call_args.kwargs['compute_type'], 'int8')
        self.assertEqual(metrics['beam_size'], 3)
        self.assertEqual(metrics['actual_compute_type'], 'int8_float32')
        model.encode.assert_not_called()
        dll.assert_not_called()
        verify.assert_called_once_with('whisper')

    def test_unsupported_compute_oom_and_actual_cpu_mismatch_never_fallback(self):
        for kwargs, message in (({'supported': {'float32'}}, 'unsupported compute'),
                                ({'failure': RuntimeError('CUDA out of memory')}, 'CUDA out of memory'),
                                ({'actual_device': 'cpu'}, 'Actual ASR backend differs'),
                                ({'actual_compute': 'float16'}, 'Actual ASR backend differs')):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex((ValueError, RuntimeError), message):
                self.load('large-v3-gpu', **kwargs)

    def test_missing_gpu_runtime_stops_before_model_admission(self):
        import asr_profiles as p
        factory = Mock()
        with patch('local_inference.verify_assets', return_value={}), patch.object(p, 'prepare_gpu_runtime', side_effect=ValueError('Missing/corrupt GPU DLL')):
            with patch.dict(sys.modules, {'faster_whisper': SimpleNamespace(WhisperModel=factory)}):
                with self.assertRaisesRegex(ValueError, 'Missing/corrupt GPU DLL'):
                    p.load_asr(1, 'large-v3-gpu')
        factory.assert_not_called()

    def test_missing_or_corrupt_large_model_stops_before_native_runtime(self):
        import local_inference as m
        import asr_profiles as p
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp)
            path=root/'models/whisper-large-v3/model.bin'
            path.parent.mkdir(parents=True)
            (root/'gpu-model-lock.json').write_text(json.dumps([dict(file='models/whisper-large-v3/model.bin',size=4,sha256='0'*64)]))
            with patch.object(m,'ROOT',root), patch.object(p,'prepare_gpu_runtime') as dll:
                for exists in (False,True):
                    if exists:
                        path.write_bytes(b'bad!')
                    with self.assertRaisesRegex(ValueError,'Missing/corrupt local asset'):
                        p.load_asr(1,'large-v3-gpu')
                dll.assert_not_called()

    def test_wrong_worker_selection_rejected(self):
        from asr_profiles import validate_asr_selection
        for metrics in ({}, dict(asr_profile='small-cpu',device='cpu',compute_type='int8',fallback=False),
                        dict(asr_profile='large-v3-gpu',device='cuda',compute_type='int8_float16',fallback=True)):
            with self.assertRaisesRegex(ValueError,'selection mismatch'):
                validate_asr_selection(metrics,'large-v3-gpu')

    def test_resident_loads_once_and_preserves_selected_beam_per_chunk(self):
        import mic_mode as m
        import numpy as np
        decoder=Mock(return_value=(iter([]),None))
        model=SimpleNamespace(transcribe=decoder)
        # Mock iterators are empty by design; this test checks adapter arguments, not quality.
        with patch('asr_profiles.load_asr',return_value=(model,dict(beam_size=5,asr_profile='large-v3-gpu'))) as load:
            with patch.object(m,'resample_pcm',return_value=np.ones(16000,dtype=np.float32)):
                resident=m.ResidentASR(2,'large-v3-gpu')
                resident.transcribe(b'\x01\x00'*16000,16000,0)
                resident.transcribe(b'\x01\x00'*16000,16000,8)
        load.assert_called_once_with(2,'large-v3-gpu')
        self.assertEqual(decoder.call_count,2)
        self.assertEqual(decoder.call_args.kwargs['beam_size'],5)
        self.assertFalse(decoder.call_args.kwargs['condition_on_previous_text'])


class GPUProvisionAndDLLs(unittest.TestCase):
    def test_missing_and_corrupt_dlls_fail_before_loading(self):
        import asr_profiles as p
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp)
            (root/'gpu-runtime-lock.json').write_text('[]')
            row=dict(file='.venv/Lib/site-packages/nvidia/cublas/bin/cublas64_12.dll',size=4,sha256='0'*64)
            (root/'gpu-dll-lock.json').write_text(json.dumps([row]))
            with patch.object(p,'ROOT',root), patch.object(p.ctypes,'WinDLL') as loader:
                for exists in (False,True):
                    if exists:
                        path=root/row['file']
                        path.parent.mkdir(parents=True)
                        path.write_bytes(b'bad!')
                    with self.assertRaisesRegex(ValueError,'Missing/corrupt GPU DLL'):
                        p.prepare_gpu_runtime()
                loader.assert_not_called()

    def test_dll_discovery_retains_cookies_and_checks_actual_loaded_paths(self):
        import asr_profiles as p
        names=['cublasLt64_12.dll','cublas64_12.dll','cudnn64_9.dll','nvrtc64_120_0.dll']
        identity={f'.venv/Lib/site-packages/nvidia/test/bin/{n}':'verified' for n in names}
        loaded={}
        events=[]
        def module_path(handle, buffer, size):
            buffer.value=loaded[handle]
            return len(buffer.value)
        kernel=SimpleNamespace(GetModuleFileNameW=module_path)
        def loader(path,**kwargs):
            if path=='kernel32':
                return kernel
            events.append(('load',str(path)))
            handle=len(loaded)+1
            loaded[handle]=str(path)
            return SimpleNamespace(_handle=handle)
        cookie=Mock()
        with patch.object(p,'_GPU_IDENTITY',None), patch.object(p,'_DLL_DIRECTORIES',[]), patch.object(p,'_DLL_MODULES',[]):
            with patch.object(p,'verify_gpu_runtime',return_value=identity) as verify:
                with patch.object(p.os,'add_dll_directory',side_effect=lambda path: (events.append(('directory',path)),cookie)[1]) as add:
                    with patch.object(p.ctypes,'WinDLL',side_effect=loader):
                        self.assertEqual(p.prepare_gpu_runtime(),identity)
                        self.assertEqual(events[0][0],'directory')
                        self.assertEqual(p._DLL_DIRECTORIES,[cookie])
                        self.assertEqual(len(p._DLL_MODULES),4)
                        self.assertEqual(p.prepare_gpu_runtime(),identity)
                        verify.assert_called_once()
                        add.assert_called_once()
                        cookie.close.assert_not_called()
                        self.assertTrue(all(str(p.ROOT) in path for kind,path in events))

    def test_gpu_provision_lock_is_not_removed_by_rejected_caller(self):
        import provision_gpu as p
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp)
            (root/'state').mkdir()
            lock=root/'state/activity.lock'
            lock.write_text('existing-owner')
            with patch.object(p,'ROOT',root), patch.object(p.sys,'executable',str(root/'.venv/Scripts/python.exe')):
                with patch.object(p,'fetch_locked') as fetch:
                    with self.assertRaises(FileExistsError):
                        p.main(['--check'])
                    fetch.assert_not_called()
            self.assertEqual(lock.read_text(),'existing-owner')


class WorkerAndMenu(unittest.TestCase):
    def test_file_worker_receives_profile_and_uses_shared_adapter(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp)
            job=root/'state/jobs/test-generation'
            job.mkdir(parents=True)
            request=job/'request.json'
            request.write_text(json.dumps(dict(protocol=1,id=job.name,stage='audio',threads=2,
                                               source='synthetic.wav',asr_profile='large-v3-gpu')))
            with patch.object(cli,'ROOT',root), patch('local_inference.offline_environment'):
                with patch('local_inference.transcribe',return_value=([{'id':1,'text':'test'}],{})) as transcribe:
                    self.assertEqual(cli.worker(request),0)
                    transcribe.assert_called_once_with(Path('synthetic.wav'),2,'large-v3-gpu')
            self.assertEqual(json.loads((job/'result.json').read_text())['status'],'ok')

    def test_resident_controller_serializes_and_validates_selected_profile(self):
        import mic_mode as m
        class Process:
            stderr=io.BytesIO(b'')
            returncode=None
            def __init__(self, argv, **kwargs):
                self.job=Path(argv[-1])
                self.config=json.loads((self.job/'config.json').read_text())
                m.publish(self.job/'ready.json',dict(protocol=1,id=self.job.name,metrics=dict(
                    asr_profile=self.config['asr_profile'],device='cuda',compute_type='int8_float16',fallback=False)))
            def poll(self):
                return self.returncode
            def kill(self):
                self.returncode=-9
            def wait(self, timeout):
                return self.returncode
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            with patch.object(cli,'ROOT',Path(tmp)), patch.object(m.subprocess,'Popen',Process):
                worker=m.MicWorker(Path('Компьютер.wav'),16000,2,5,asr_profile='large-v3-gpu')
                self.assertEqual(worker.process.config['asr_profile'],'large-v3-gpu')
                self.assertEqual(worker.metrics['device'],'cuda')
                worker.close()
                self.assertEqual(worker.process.poll(),-9)

    def test_menu_explicit_small_choice_and_gpu_default_are_visible(self):
        import launch_menu as m
        for answer,profile,device,label in (('2','small-cpu','cpu','small / CPU / int8'),
                                             ('1','large-v3-gpu','cuda','large-v3 / CUDA / int8_float16'),
                                             ('','gigaam-v4-gpu','cuda','GigaAM-v4 / CUDA / native streaming trial')):
            with patch('builtins.input',side_effect=['2','Тест','synthetic.wav',answer,'','','y']):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    argv=m.configure()
            self.assertIn(profile,argv)
            self.assertEqual(argv[argv.index('--device')+1],device)
            self.assertIn(label,output.getvalue())
            self.assertIn('НЕ будет',output.getvalue())


class GPUCaptureSelection(unittest.TestCase):
    def setUp(self):
        import test_mic
        test_mic.MicPipeline.setUp(self)
        self.args.asr_profile='large-v3-gpu'
        self.args.device='cuda'
        self.args.output_index=9
        self.args.consent_system_audio=True
        self.Capture.identity={'output_index':9,'output_name':'synthetic output'}

    def tearDown(self):
        import test_mic
        test_mic.MicPipeline.tearDown(self)

    def test_system_profile_passed_before_start_and_qwen_stays_separate(self):
        import system_audio
        calls=[]
        parent=self.Worker
        class Worker(parent):
            def __init__(self,*args,**kwargs):
                calls.append(kwargs['asr_profile'])
                super().__init__(*args,**kwargs)
        def notes(stage,source,threads,timeout):
            self.assertEqual(stage,'notes')
            self.assertIn('worker-closed',self.events)
            from test_summary import draft
            rows = json.loads(source.read_text(encoding='utf-8'))
            return dict(notes=draft([s['id'] for s in rows]), metrics={'device':'cpu'})
        self.assertEqual(system_audio.run_system(self.args,capture_factory=self.Capture,worker_factory=Worker,notes_worker=notes),0)
        self.assertEqual(calls,['large-v3-gpu'])
        self.assertLess(self.events.index('loaded-once'),self.events.index('start'))

    def test_programmatic_capture_device_conflict_fails_before_assets_or_capture(self):
        import system_audio
        self.args.device='cpu'
        capture=Mock(side_effect=AssertionError('capture factory reached on incompatible device/profile'))
        with patch('local_inference.verify_assets') as assets:
            with self.assertRaisesRegex(ValueError,'conflicts'):
                system_audio.run_system(self.args,capture_factory=capture)
            assets.assert_not_called()
        capture.assert_not_called()

    def test_gpu_oom_preflight_never_starts_capture_and_keeps_partial_marker(self):
        import system_audio
        def broken(*args,**kwargs):
            self.assertEqual(kwargs['asr_profile'],'large-v3-gpu')
            raise RuntimeError('CUDA out of memory; no fallback')
        with self.assertRaisesRegex(RuntimeError,'CUDA out of memory'):
            system_audio.run_system(self.args,capture_factory=self.Capture,worker_factory=broken)
        self.assertNotIn('start',self.events)
        self.assertTrue(list((self.root/'Vault').glob('Разговоры/*/НЕ ЗАВЕРШЕНО.md')))
        self.assertFalse(list((self.root/'Vault').glob('Разговоры/*/Заметки.md')))


if __name__ == '__main__':
    unittest.main()

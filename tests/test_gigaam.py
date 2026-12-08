"""Offline deterministic GigaAM contract tests; native trials live in retained evidence."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

class GigaAMContracts(unittest.TestCase):
    def test_explicit_gpu_profile_is_not_whisper_and_no_cpu_override(self):
        from asr_profiles import profile_config,resolve_profile,validate_asr_selection
        cfg=profile_config('gigaam-v4-gpu')
        self.assertEqual(cfg['group'],'gigaam-v4')
        self.assertEqual((cfg['device'],cfg['compute_type']),('cuda','float16_encoder_float32_heads'))
        self.assertEqual(resolve_profile('mic','gigaam-v4-gpu'),('gigaam-v4-gpu','cuda'))
        with self.assertRaises(ValueError):resolve_profile('mic','gigaam-v4-gpu','cpu')
        with self.assertRaises(ValueError):validate_asr_selection(dict(asr_profile='large-v3-gpu'),'gigaam-v4-gpu')

    def test_resident_protocol_has_explicit_flush_even_without_tail_pcm(self):
        import mic_mode as m
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            w=m.MicWorker.__new__(m.MicWorker)
            w.job=Path(tmp); w.seq=0; w.pending=None
            w.finish(16000)
            value=json.loads((w.job/'input.json').read_text())
            self.assertEqual((value['start'],value['count'],value['final']),(16000,0,True))
            self.assertEqual(w.pending[:2],(16000,0))

    def test_gigaam_file_dispatch_does_not_import_whisper(self):
        import local_inference as m
        with patch('gigaam_adapter.transcribe_file',return_value=('segments','metrics')) as decode:
            self.assertEqual(m.transcribe(Path('synthetic.wav'),2,'gigaam-v4-gpu'),('segments','metrics'))
        decode.assert_called_once_with(Path('synthetic.wav'),2)

class NativePublication(unittest.TestCase):
    def adapter(self):
        from gigaam_adapter import GigaAMResident
        a=GigaAMResident.__new__(GigaAMResident)
        a.samples=32000; a.origin=0; a.last_end=0; a.chars=0
        a.stream=SimpleNamespace(decoder_states={'e2e':SimpleNamespace(tokens=[])})
        a.update_metrics=Mock()
        return a

    def test_completed_word_deltas_are_not_republished_and_times_are_monotonic(self):
        a=self.adapter()
        word=lambda t,s,e:SimpleNamespace(text=t,start=s,end=e)
        first=a._rows({'e2e':SimpleNamespace(words=[word('Привет',0.2,0.5)])})
        second=a._rows({'e2e':SimpleNamespace(words=[word('мир',0.4,3.0)])})
        self.assertEqual(first,[dict(text='Привет\n',start=0.2,end=0.5)])
        self.assertEqual(second,[dict(text='мир\n',start=0.5,end=2.0)])
        self.assertNotIn('Привет',second[0]['text'])
        self.assertEqual(a._rows({'e2e':SimpleNamespace(words=[])}),[])

    def test_native_token_growth_and_invalid_word_fail_instead_of_truncating(self):
        from gigaam_adapter import MAX_STREAM_TOKENS
        a=self.adapter();a.stream.decoder_states['e2e'].tokens=[0]*(MAX_STREAM_TOKENS+1)
        with self.assertRaisesRegex(ValueError,'token limit'):a._rows({'e2e':SimpleNamespace(words=[])})
        a=self.adapter()
        for text,start,end in [('x'*320,0,1),('x',float('nan'),1)]:
            with self.assertRaisesRegex(ValueError,'Invalid native'):
                a._rows({'e2e':SimpleNamespace(words=[SimpleNamespace(text=text,start=start,end=end)])})

    def test_runtime_wrong_venv_fails_before_native_import(self):
        import gigaam_adapter as a
        with patch.object(a.sys,'prefix',str(ROOT/'.venv')):
            with self.assertRaisesRegex(ValueError,'separate pinned'):a.verify_runtime()

    def test_missing_model_checks_before_import(self):
        import gigaam_adapter as a
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp)
            rows=[dict(file=f'models/gigaam-v4/missing{i}',size=1,sha256='0'*64) for i in range(7)]
            (root/'gigaam-model-lock.json').write_text(json.dumps(rows))
            with patch.object(a,'ROOT',root),self.assertRaisesRegex(ValueError,'Missing/corrupt GigaAM'):
                a.verify_assets()

    def test_windows_transient_read_retry_is_bounded_and_content_errors_are_not_hidden(self):
        import mic_mode as m
        p=Mock();p.open.side_effect=[PermissionError(),io.BytesIO(b'{"ok":true}')]
        with patch.object(m.time,'sleep') as sleep:
            self.assertEqual(m.read_message(p),{'ok':True})
            sleep.assert_called_once_with(.01)
        p=Mock();p.open.side_effect=PermissionError()
        with patch.object(m.time,'sleep') as sleep,self.assertRaises(PermissionError):m.read_message(p)
        self.assertEqual(sleep.call_count,20)
        p=Mock();p.open.return_value=io.BytesIO(b'{')
        with self.assertRaises(json.JSONDecodeError):m.read_message(p)

    def test_native_controller_accepts_late_completed_words_only_after_explicit_flush(self):
        import test_mic
        import meeting_notes as cli
        case=test_mic.MicPipeline();case.setUp()
        try:
            case.args.asr_profile='gigaam-v4-gpu';case.args.device='cuda'
            events=case.events
            class Worker(case.Worker):
                job_owner=SimpleNamespace(closed=True)
                native_streaming=True
                def poll(self):
                    if self.pending is None:return None
                    start,count=self.pending;self.pending=None
                    events.append(('processed',start,count))
                    return {'segments':[] if count else [dict(text='Финальное слово.\n',start=0,end=start/16000)],'seconds':.001}
                def finish(self,start):
                    events.append('native-flush');self.pending=(start,0)
            def notes(stage,source,threads,timeout):
                rows=json.loads(source.read_text(encoding='utf-8'))
                self.assertEqual(rows,[dict(id=1,text='Финальное слово.\n',start=0,end=16.35)])
                from test_summary import draft
                return dict(notes=draft([1]),metrics={})
            self.assertEqual(case.run_pipeline(worker=Worker,notes=notes),0)
            self.assertLess(events.index('stop'),events.index('native-flush'))
            self.assertEqual(events.count('native-flush'),1)
            self.assertTrue(json.loads((case.run_path()/'asr.json').read_text())['job_descendants_quiescent'])
        finally:case.tearDown()

class ProvisioningGuards(unittest.TestCase):
    def test_setup_has_explicit_app_cache_even_with_isolated_pip(self):
        import provision_gigaam as p
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp);python=root/'.venv-gigaam/Scripts/python.exe'
            python.parent.mkdir(parents=True);python.write_bytes(b'not executable fixture')
            with patch.object(p,'ROOT',root),patch.object(p,'locks',return_value=[]),patch.object(p,'download'),patch.object(p,'inspect_wheels'),patch.object(p,'check_artifacts'):
                with patch.object(p.subprocess,'run') as run,contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(p.main([]),0)
                    install=run.call_args_list[0].args[0]
                    self.assertEqual(install[install.index('--cache-dir')+1],str(root/'cache/pip'))
                    for flag in ('--isolated','--no-index','--no-deps','--require-hashes','--only-binary=:all:'):
                        self.assertIn(flag,install)
            self.assertFalse((root/'state/activity.lock').exists())

    def test_wheel_inspection_creates_report_directory_on_clean_checkout(self):
        import provision_gigaam as p
        import zipfile
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp)
            wheel=root/'fixture.whl'
            with zipfile.ZipFile(wheel,'w') as archive:
                archive.writestr('fixture-1.dist-info/METADATA','Name: fixture\nVersion: 1\n')
                archive.writestr('fixture-1.dist-info/LICENSE','Synthetic test license')
            (root/'gigaam-runtime-lock.json').write_text(json.dumps([
                dict(name='fixture',version='1',file=wheel.name)]))
            with patch.object(p,'ROOT',root):
                p.inspect_wheels()
            report=json.loads((root/'evidence/gigaam-implementation/wheel-inspection.json').read_text())
            self.assertEqual(report[0]['file'],wheel.name)
            self.assertEqual(report[0]['startup_hooks'],{})

    def test_existing_live_lock_is_not_removed_or_bypassed_by_setup(self):
        import provision_gigaam as p
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp);(root/'state').mkdir();lock=root/'state/activity.lock';lock.write_text('existing owner')
            with patch.object(p,'ROOT',root),patch.object(p,'download') as fetch:
                with self.assertRaises(FileExistsError):p.main([])
                fetch.assert_not_called()
            self.assertEqual(lock.read_text(),'existing owner')

    def test_native_flush_parser_publishes_tail_and_exits_normally(self):
        import meeting_notes as cli
        import mic_mode as m
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as tmp:
            root=Path(tmp);job=root/'state/jobs/generation';job.mkdir(parents=True)
            config=dict(protocol=1,id=job.name,threads=1,source=str(root/'Vault/Микрофон.wav'),rate=16000,
                        source_mode='mic',asr_profile='gigaam-v4-gpu')
            (job/'config.json').write_text(json.dumps(config))
            (job/'input.json').write_text(json.dumps(dict(protocol=1,id=job.name,seq=1,start=0,count=0,final=True)))
            model=SimpleNamespace(metrics={'test':True},finish=Mock(return_value=[]))
            with patch.object(cli,'ROOT',root),patch.object(cli,'VAULT',root/'Vault'),patch('local_inference.offline_environment'),patch.object(m,'ResidentASR',return_value=model):
                self.assertEqual(m.worker(str(job)),0)
            model.finish.assert_called_once()
            value=json.loads((job/'output.json').read_text())
            self.assertEqual((value['seq'],value['final'],value['segments']),(1,True,[]))

if __name__=='__main__':unittest.main()

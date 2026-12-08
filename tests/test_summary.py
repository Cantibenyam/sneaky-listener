"""Generated-note contracts. Synthetic text only; fake inference is not a quality oracle."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import meeting_notes as cli
import notes_core as core

SOURCE = ('Сжатие записей обсуждали потому, что читать весь разговор долго.\n'
          'Предлагали запуск в пятницу, но возразили: тесты ещё не готовы. Решения нет.\n'
          'Кто проверит тесты, не определили.\n')
RECAP = 'Обсуждение касалось сокращения времени на чтение записей; дата запуска остаётся открытой.'
DETAIL = 'Пятничный запуск лишь предложен: готовность тестов вызывает возражения, ответственный не выбран.'


def draft(ids=None):
    ids = ids or [1, 2, 3]
    return {'version': 2, 'parts': [{'source_ids': ids,
        'summary': [{'text': RECAP, 'ids': ids[:2]}],
        'notes': [{'text': DETAIL, 'ids': ids[1:] or ids}]}]}


class GeneratedNotesAcceptance(unittest.TestCase):
    def test_default_file_path_publishes_recap_and_context_not_only_quotes(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            root = Path(temp)
            source = root / 'source.txt'
            source.write_bytes(SOURCE.encode('utf-8'))  # stable LF fixture; Windows must not rewrite it
            args = SimpleNamespace(mode='text', input=str(source), title='Итог', threads=1, deadline=30)
            # Legacy decoy intentionally allows the old caller to finish normally: RED must
            # expose missing generated output, not fail because of a missing fake-worker key.
            response = {'notes': draft(), 'topics': [{'title': 'Обсуждение', 'ids': [1, 2, 3]}], 'metrics': {}}
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'VAULT', root / 'Vault'):
                with patch.object(cli, 'call_worker', return_value=response), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.run(args), 0)
            run = next((root / 'Vault/Разговоры').iterdir())
            note = (run / 'Заметки.md').read_text(encoding='utf-8')
            self.assertIn(RECAP, note, 'Default notes must contain a generated recap, not an index of quotations')
            self.assertIn(core.safe_text(DETAIL), note)  # Markdown punctuation must be escaped, not omitted.
            self.assertNotIn('> Сжатие записей обсуждали', note)
            self.assertEqual((run / 'Расшифровка.txt').read_text(encoding='utf-8'), SOURCE)
            self.assertEqual(json.loads((run / 'segments.json').read_text(encoding='utf-8')), core.text_segments(SOURCE))
            self.assertFalse((run / 'НЕ ЗАВЕРШЕНО.md').exists())

    def test_saved_audio_routes_selected_profile_then_same_summary_renderer(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            root = Path(temp)
            source = root / 'synthetic.wav'
            source.write_bytes(b'fixture-only; audio decoding is mocked')
            rows = core.text_segments(SOURCE)
            for i, row in enumerate(rows):
                row.update(start=float(i), end=float(i + 1))
            args = SimpleNamespace(mode='audio', input=str(source), title='Аудио', threads=1,
                                   deadline=30, asr_profile='large-v3-gpu')
            calls = []
            def worker(stage, source, threads, timeout, **kwargs):
                calls.append((stage, kwargs))
                return {'segments': rows, 'metrics': {'asr_profile': 'large-v3-gpu'}} if stage == 'audio' else {'notes': draft(), 'metrics': {}}
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'VAULT', root / 'Vault'):
                with patch.object(cli, 'call_worker', side_effect=worker), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.run(args), 0)
            self.assertEqual(calls, [('audio', {'asr_profile': 'large-v3-gpu'}), ('notes', {})])
            run = next((root / 'Vault/Разговоры').iterdir())
            self.assertIn(RECAP, (run / 'Заметки.md').read_text(encoding='utf-8'))
            self.assertEqual(json.loads((run / 'run.json').read_text(encoding='utf-8'))['notes_version'], 2)


class SummaryValidation(unittest.TestCase):
    def test_exact_duplicate_optional_note_is_coalesced_preserving_citations(self):
        # The former cosmetic-duplicate failure is superseded explicitly by the repair brief.
        # Keep the meaningful recap and validate every raw citation BEFORE removing redundancy.
        value = draft()
        value['parts'][0]['summary'][0]['ids'] = [1]
        value['parts'][0]['notes'] = [{'text': RECAP.upper(), 'ids': [2, 3]}]
        stats = {}
        checked = core.validate_notes(value, [1, 2, 3])
        self.assertEqual(checked['parts'][0]['summary'], [{'text': RECAP, 'ids': [1, 2, 3]}])
        self.assertEqual(checked['parts'][0]['notes'], [])
        core.validate_notes(value, [1, 2, 3], normalization=stats)
        self.assertEqual(stats['duplicate_items_removed'], 1)

    def test_ordinary_whitespace_normalized_without_changing_words_or_size_bound(self):
        from local_inference import parse_note_output
        raw = {'summary': [{'text': '  Причину не измерили.\r\nСжатие спорно:\tподписи мелкие.\nРешили сначала измерить.  ', 'ids': [1, 2, 3]}], 'notes': []}
        stats = {}
        checked = parse_note_output({'finish_reason': 'stop', 'text': json.dumps(raw)}, {1, 2, 3})
        self.assertEqual(checked['summary'][0]['text'], 'Причину не измерили. Сжатие спорно: подписи мелкие. Решили сначала измерить.')
        parse_note_output({'finish_reason': 'stop', 'text': json.dumps(raw)}, {1, 2, 3}, normalization=stats)
        self.assertEqual(stats['whitespace_items_normalized'], 1)
        raw['summary'][0]['text'] = '\n' * 420 + 'Я'
        with self.assertRaises(ValueError):
            parse_note_output({'finish_reason': 'stop', 'text': json.dumps(raw)}, {1, 2, 3})

    def test_duplicate_with_invalid_citation_is_not_discarded_to_hide_failure(self):
        value = draft()
        value['parts'][0]['notes'] = [{'text': RECAP, 'ids': [99]}]
        with self.assertRaisesRegex(ValueError, 'отсутствующий'):
            core.validate_notes(value, [1, 2, 3])

    def test_duplicate_merge_never_exceeds_citation_bound_or_drops_provenance(self):
        value = {'summary': [{'text': RECAP, 'ids': list(range(1, 13))}],
                 'notes': [{'text': RECAP, 'ids': list(range(13, 25))}]}
        stats = {}
        checked = core.validate_note_part(value, set(range(1, 25)), normalization=stats)
        self.assertEqual(checked, value)  # keep the redundant item rather than lose citations or exceed 12
        self.assertEqual(stats['duplicate_items_retained_citation_limit'], 1)

    def test_normalization_warning_and_counts_are_published_with_nonempty_recap(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            vault = Path(temp)
            run = core.new_run(vault, 'Нормализация')
            rows = core.text_segments(SOURCE)
            value = draft()
            value['parts'][0]['notes'] = copy.deepcopy(value['parts'][0]['summary'])
            metrics = {}
            core.write_transcript(run, vault, rows, 'synthetic.txt', 'a' * 64)
            core.write_notes(run, vault, rows, value, metrics)
            note = (run / 'Заметки.md').read_text(encoding='utf-8')
            self.assertEqual(note.count(RECAP), 1)
            self.assertIn('точные повторы', note)
            self.assertEqual(metrics['prose_normalization']['duplicate_items_removed'], 1)
            self.assertIn('## Кратко', note)
            self.assertNotIn('## Контекст и важные детали', note)

    def test_malformed_oversized_and_nonexistent_citations_are_rejected(self):
        mutations = [
            lambda d: d.update(version=1),
            lambda d: d.update(version=True),
            lambda d: d.update(parts=[]),
            lambda d: d['parts'][0].update(command='run'),
            lambda d: d['parts'][0].update(summary=[]),
            lambda d: d['parts'][0].update(notes=[{'text': 'Русский текст', 'ids': [1]}] * 5),
        ]
        for key, value in [('text', 'Я' * 421), ('text', ''), ('text', 'English only'),
                           ('text', 'Первая\x0bстрока'), ('text', 'Скрыто\u202eтекст'),
                           ('text', 'Нуль\x00текст'), ('text', 'Разделитель\u2028текст'),
                           ('ids', [99]), ('ids', [True]), ('ids', []), ('ids', [1] * 13)]:
            mutations.append(lambda d, k=key, v=value: d['parts'][0]['summary'][0].update({k: v}))
        for mutate in mutations:
            value = draft()
            mutate(value)
            with self.subTest(value=value), self.assertRaises(ValueError):
                core.validate_notes(value, [1, 2, 3])

    def test_source_coverage_and_per_part_citation_scope_are_enforced(self):
        import local_inference as inference
        for ids in ([1, 2], [1, 2, 3, 3], [3, 2, 1], [1, 2, 99]):
            value = draft()
            value['parts'][0]['source_ids'] = ids
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                core.validate_notes(value, [1, 2, 3])
        with self.assertRaises(ValueError):
            inference.parse_note_output({'finish_reason': 'stop', 'text': json.dumps(
                {'summary': [{'text': 'Русский итог', 'ids': [2]}], 'notes': []})}, {1})

    def test_truncated_invalid_json_duplicate_keys_and_oversized_output_fail_closed(self):
        from local_inference import parse_note_output
        for choice in ({'finish_reason': 'length', 'text': '{}'},
                       {'finish_reason': 'stop', 'text': '{'},
                       {'finish_reason': 'stop', 'text': ' ' * 12001},
                       {'finish_reason': 'stop', 'text': '{"summary":[],"summary":[],"notes":[]}'},
                       {'finish_reason': 'stop', 'text': '{"summary":[],"notes":[]} trailing'}):
            with self.subTest(choice=str(choice)[:90]), self.assertRaises(ValueError):
                parse_note_output(choice, {1})

    def test_all_parts_validated_before_publication(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            vault = Path(temp)
            run = core.new_run(vault, 'Отказ')
            value = draft()
            value['parts'].append({'source_ids': [4], 'summary': [{'text': 'Последняя часть', 'ids': [99]}], 'notes': []})
            with self.assertRaises(ValueError):
                core.write_notes(run, vault, core.text_segments(SOURCE + 'Конец\n'), value, {})
            self.assertFalse((run / 'Заметки.md').exists())
            self.assertFalse((run / 'run.json').exists())

    def test_generated_markup_and_source_are_inert_and_links_resolve(self):
        import re
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            vault = Path(temp)
            run = core.new_run(vault, 'Безопасно')
            source = SOURCE + '<script>x</script> [[secret]] ![x](file:///secret) https://bad.test\n'
            rows = core.text_segments(source)
            core.write_transcript(run, vault, rows, 'synthetic.txt', 'a' * 64)
            value = draft([s['id'] for s in rows])
            value['parts'][0]['notes'][0]['text'] = 'Текст <script>x</script> [[secret]] ![x](file:///secret) https://bad.test `run`'
            core.write_notes(run, vault, rows, value, {})
            note = (run / 'Заметки.md').read_text(encoding='utf-8')
            for active in ('<script>', '[[secret]]', '![x]', 'https://bad.test', '`run`'):
                self.assertNotIn(active, note)
            links = re.findall(r'\[\[([^|]+)\|[^\]]+\]\]', note)
            self.assertGreater(len(links), 1)
            for link in links:
                path, _, block = link.partition('#')
                target = vault / (path + '.md')
                self.assertTrue(target.is_file(), link)
                if block:
                    self.assertIn(block, target.read_text(encoding='utf-8'))
            self.assertEqual((run / 'Расшифровка.txt').read_text(encoding='utf-8'), source)
            self.assertEqual(sorted(p.name for p in run.iterdir()),
                             ['run.json', 'segments.json', 'Заметки.md', 'Расшифровка.md', 'Расшифровка.txt'])

    def test_chunkwise_summary_explicitly_is_not_a_global_recap(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            vault = Path(temp)
            run = core.new_run(vault, 'Части')
            rows = core.text_segments('Первая мысль\nВторая мысль\n')
            parts = [draft([i])['parts'][0] for i in (1, 2)]
            core.write_transcript(run, vault, rows, 'synthetic.txt', 'a' * 64)
            core.write_notes(run, vault, rows, {'version': 2, 'parts': parts}, {})
            note = (run / 'Заметки.md').read_text(encoding='utf-8')
            self.assertIn('НЕ единый общий итог', note)
            self.assertIn('Часть 1 из 2', note)
            self.assertIn('Часть 2 из 2', note)

    def test_bad_notes_keep_file_run_partial(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            root = Path(temp)
            source = root / 'source.txt'
            source.write_bytes(SOURCE.encode('utf-8'))
            value = draft()
            value['parts'][0]['summary'][0]['ids'] = [99]
            args = SimpleNamespace(mode='text', input=str(source), title='Отказ', threads=1, deadline=30)
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'VAULT', root / 'Vault'):
                with patch.object(cli, 'call_worker', return_value={'notes': value, 'metrics': {}}):
                    with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                        cli.run(args)
            run = next((root / 'Vault/Разговоры').iterdir())
            self.assertTrue((run / 'НЕ ЗАВЕРШЕНО.md').exists())
            self.assertTrue((run / 'Ошибка.txt').exists())
            self.assertFalse((run / 'Заметки.md').exists())


class OrganizeBoundary(unittest.TestCase):
    def model(self, *, truncate_last=False):
        from unittest.mock import Mock
        import local_inference as inference
        grammars = []
        def grammar(text, verbose=False):
            value = json.loads(text)
            grammars.append(value)
            return value
        model = Mock()
        model.metadata = {'general.architecture': 'qwen2'}
        model.tokenize.side_effect = lambda data, **kw: list(range(len(data) // 4))
        def completion(**kw):
            allowed = kw['grammar']['properties']['summary']['items']['properties']['ids']['items']['enum']
            return {'choices': [{'finish_reason': 'length' if truncate_last and len(grammars) == 2 else 'stop',
                     'text': json.dumps({'summary': [{'text': 'Обсуждение требует проверки.', 'ids': [allowed[-1]]}], 'notes': []})}],
                    'usage': {'completion_tokens': 30}}
        model.create_completion.side_effect = completion
        runtime = SimpleNamespace(Llama=Mock(return_value=model), LlamaGrammar=SimpleNamespace(from_json_schema=grammar))
        return model, runtime, grammars

    def test_adapter_processes_every_chunk_grammar_is_scoped_and_cpu_only(self):
        import local_inference as inference
        model, runtime, grammars = self.model()
        rows = [{'id': i, 'text': f'Мысль {i}.'} for i in range(1, 42)]
        with patch.dict(sys.modules, {'llama_cpp': runtime}), patch.object(inference, 'verify_assets', return_value={}):
            notes, metrics = inference.organize(rows, 2)
        self.assertEqual([i for p in notes['parts'] for i in p['source_ids']], list(range(1, 42)))
        self.assertEqual(len(grammars), 2)
        self.assertEqual(grammars[-1]['properties']['summary']['items']['properties']['ids']['items']['enum'], [41])
        self.assertEqual(runtime.Llama.call_args.kwargs['n_gpu_layers'], 0)
        self.assertEqual(metrics['summary_scope'], 'chunkwise-not-global')
        for call in model.create_completion.call_args_list:
            self.assertLess(len(call.kwargs['prompt']) + call.kwargs['max_tokens'], inference.CONTEXT)
        model.close.assert_called_once()

    def test_last_chunk_truncation_closes_model_and_returns_no_partial_notes(self):
        import local_inference as inference
        model, runtime, _ = self.model(truncate_last=True)
        rows = [{'id': i, 'text': 'Мысль.'} for i in range(1, 42)]
        with patch.dict(sys.modules, {'llama_cpp': runtime}), patch.object(inference, 'verify_assets', return_value={}):
            with self.assertRaisesRegex(ValueError, 'лимита вывода'):
                inference.organize(rows, 2)
        self.assertEqual(model.create_completion.call_count, 2)
        model.close.assert_called_once()

    def test_oversized_duplicate_or_too_many_source_chunks_are_rejected(self):
        import local_inference as inference
        for rows in ([{'id': 1, 'text': 'Я' * 321}], [{'id': True, 'text': 'Речь'}],
                     [{'id': 1, 'text': 'Речь'}] * 2):
            with self.subTest(rows=str(rows)[:60]), self.assertRaises(ValueError):
                inference.pack_segments(rows, lambda text: 10)
        with patch.object(inference, 'MAX_CHUNKS', 1), self.assertRaises(ValueError):
            inference.pack_segments([{'id': i, 'text': 'Речь'} for i in range(1, 42)], lambda text: 10)

    def test_notes_worker_returns_versioned_prose_contract(self):
        with tempfile.TemporaryDirectory(dir=ROOT / 'tests') as temp:
            root = Path(temp)
            job = root / 'state/jobs/test-summary'
            job.mkdir(parents=True)
            source = root / 'Vault/segments.json'
            source.parent.mkdir()
            source.write_text(json.dumps(core.text_segments(SOURCE)), encoding='utf-8')
            request = job / 'request.json'
            request.write_text(json.dumps(dict(protocol=1, id=job.name, stage='notes', source=str(source), threads=1)))
            with patch.object(cli, 'ROOT', root), patch.object(cli, 'VAULT', source.parent):
                with patch('local_inference.offline_environment'), patch('local_inference.organize', return_value=(draft(), {})):
                    self.assertEqual(cli.worker(request), 0)
            result = json.loads((job / 'result.json').read_text(encoding='utf-8'))
            self.assertEqual(result['notes'], draft())
            self.assertNotIn('topics', result)


if __name__ == '__main__':
    unittest.main()

"""Local file/microphone-to-Obsidian CLI. No server or cloud fallback."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from notes_core import (MAX_AUDIO_BYTES, MAX_TEXT_BYTES, contained, new_run, safe_name,
                        sha256_file, text_segments, write_new, write_notes, write_transcript)

ROOT = Path(__file__).resolve().parent
VAULT = ROOT / 'Vault'
AUDIO_SUFFIXES = {'.wav', '.mp3', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.wma', '.mp4'}
PROTOCOL = 1


def worker(request_path):
    from local_inference import offline_environment, organize, transcribe
    offline_environment()
    request_path = contained(ROOT / 'state/jobs', Path(request_path).absolute())
    if request_path.name != 'request.json' or request_path.stat().st_size > 4096:
        raise ValueError('Invalid worker request')
    request = json.loads(request_path.read_text(encoding='utf-8'))
    job = request_path.parent
    result = {'protocol': PROTOCOL, 'id': job.name, 'status': 'error'}
    try:
        if (request['protocol'] != PROTOCOL or request['id'] != job.name
                or not 1 <= request['threads'] <= 16):
            raise ValueError('Incompatible worker request')
        if request['stage'] == 'audio':
            segments, metrics = transcribe(Path(request['source']), request['threads'], request['asr_profile'])
            result.update(status='ok', segments=segments, metrics=metrics)
        elif request['stage'] == 'notes':
            source = contained(VAULT, Path(request['source']))
            if source.name != 'segments.json' or source.stat().st_size > 16 * 1024**2:
                raise ValueError('Invalid notes source')
            segments = json.loads(source.read_text(encoding='utf-8'))
            notes, metrics = organize(segments, request['threads'])
            result.update(status='ok', notes=notes, metrics=metrics)
        else:
            raise ValueError('Unknown stage')
    except Exception as error:
        result.update(error=f'{type(error).__name__}: {error}'[:4000], traceback=traceback.format_exc()[-12000:])
    if result['status'] == 'ok':
        from resource_usage import process_peaks
        result['metrics'].update(process_peaks())
    write_new(job / 'result.json', json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result['status'] == 'ok' else 1


def call_worker(stage, source, threads, timeout, asr_profile=None):
    base = contained(ROOT, ROOT / 'state/jobs')
    base.mkdir(parents=True, exist_ok=True)
    job = base / uuid.uuid4().hex
    job.mkdir()
    request = job / 'request.json'
    payload = dict(protocol=PROTOCOL, id=job.name, stage=stage, source=str(source), threads=threads)
    if stage == 'audio':
        from asr_profiles import profile_config
        profile_config(asr_profile)  # no default in the cross-process protocol
        payload['asr_profile'] = asr_profile
    write_new(request, json.dumps(payload, ensure_ascii=False))
    env = dict(os.environ, PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               TEMP=str(ROOT / 'cache/tmp'), TMP=str(ROOT / 'cache/tmp'))
    contained(ROOT, Path(env['TEMP'])).mkdir(parents=True, exist_ok=True)
    process = None
    job_owner = None
    terminal = 'failed'
    diagnostics = {}
    stderr_thread = None
    log_state = {'bytes': 0, 'error': None}
    def drain_stderr(pipe):
        try:
            with (job / 'stderr.log').open('xb') as log:
                while True:
                    data = pipe.read(4096)
                    if not data:
                        break
                    keep = max(0, 256 * 1024 - log_state['bytes'])
                    log.write(data[:keep])
                    log_state['bytes'] += len(data)
        except Exception as error:
            log_state['error'] = str(error)
        finally:
            pipe.close()
    try:
        options = dict(cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                       | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
        if stage == 'audio' and asr_profile == 'gigaam-v4-gpu':
            from gigaam_adapter import worker_python
            from gigaam_process import spawn
            process, job_owner = spawn([worker_python(), str(ROOT / 'meeting_notes.py'), '_worker', str(request)], **options)
        else:
            process = subprocess.Popen([sys.executable, str(ROOT / 'meeting_notes.py'), '_worker', str(request)], **options)
        stderr_thread = threading.Thread(target=drain_stderr, args=(process.stderr,), daemon=True)
        stderr_thread.start()
        try:
            process.wait(timeout=max(0.01, timeout))
        except subprocess.TimeoutExpired:
            terminal = 'timeout'
            raise TimeoutError('Истёк общий deadline. Собственный worker остановлен; частичный вывод не публикуется.')
        result_path = job / 'result.json'
        if not result_path.is_file() or result_path.stat().st_size > 16 * 1024**2:
            raise RuntimeError(f'Worker завершился без ограниченного результата (exit={process.returncode})')
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if result.get('protocol') != PROTOCOL or result.get('id') != job.name:
            raise RuntimeError('Несовместимый или устаревший результат worker')
        if process.returncode or result.get('status') != 'ok':
            diagnostics = {k: result[k] for k in ('error', 'traceback') if k in result}
            raise RuntimeError(result.get('error', 'Worker failed') + f' (диагностика: {job}/status.json)')
        if stage == 'audio':
            from asr_profiles import validate_asr_selection
            validate_asr_selection(result['metrics'], asr_profile)
        terminal = 'ok'
        return result
    except KeyboardInterrupt:
        terminal = 'cancelled'
        raise
    finally:
        if job_owner is not None:
            job_owner.close(process)  # venv redirector AND native Python child must be quiescent before notes
        elif process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=15)  # failure to confirm exit is surfaced, never called successful cleanup
        if stderr_thread is not None:
            stderr_thread.join(timeout=5)
            if stderr_thread.is_alive() or log_state['error']:
                raise RuntimeError('Не удалось подтвердить завершение записи диагностики worker')
        status = dict(protocol=PROTOCOL, id=job.name, stage=stage, status=terminal,
                      stderr_bytes=log_state['bytes'], stderr_truncated=log_state['bytes'] > 256 * 1024,
                      pid=process.pid if process else None,
                      exit=process.returncode if process else None,
                      job_descendants_quiescent=job_owner.closed if job_owner is not None else None, **diagnostics)
        write_new(job / 'status.json', json.dumps(status, ensure_ascii=False, indent=2))
        # Do not retain duplicate private transcript data in IPC files.
        request.unlink(missing_ok=True)
        (job / 'result.json').unlink(missing_ok=True)


def read_text_source(source):
    with source.open('rb') as f:
        raw = f.read(MAX_TEXT_BYTES + 1)
    if len(raw) > MAX_TEXT_BYTES:
        raise ValueError('Файл вырос сверх разрешённого размера во время чтения')
    return raw.decode('utf-8-sig'), hashlib.sha256(raw).hexdigest()


def run(args):
    if args.mode == 'mic':
        from mic_mode import input_devices, run_mic
        return input_devices() if args.list_mics else run_mic(args)
    if args.mode == 'system':
        from system_audio import output_devices, run_system
        return output_devices() if args.list_outputs else run_system(args)
    started = time.monotonic()
    safe_name(args.title)
    if len(args.title) > 32:
        raise ValueError('Название обсуждения: максимум 32 символа (ограничение Windows путей)')
    if not 1 <= args.threads <= 16 or not 1 <= args.deadline <= 86400:
        raise ValueError('threads: 1–16; deadline: 1–86400 секунд')
    source = Path(args.input).expanduser()
    if source.drive.startswith('\\\\'):
        raise ValueError('Сетевые UNC-пути не поддерживаются: используйте локальный файл')
    source = source.resolve(strict=True)
    if source.drive.startswith('\\\\'):
        raise ValueError('Исходный путь перенаправлен на сетевой UNC-ресурс')
    if not source.is_file():
        raise ValueError('Вход должен быть обычным файлом')
    text_mode = args.mode == 'text'
    maximum = MAX_TEXT_BYTES if text_mode else MAX_AUDIO_BYTES
    if source.stat().st_size > maximum:
        raise ValueError(f'Вход превышает предел {maximum} байт; разделите файл явно')
    if not text_mode and source.suffix.lower() not in AUDIO_SUFFIXES:
        raise ValueError('Неподдерживаемое расширение аудио')
    if text_mode and source.suffix.lower() not in {'.txt', '.md'}:
        raise ValueError('Для text используйте UTF-8 .txt или .md')
    # Refuse redirection of every writable root before starting a worker.
    for folder in (VAULT, ROOT / 'state', ROOT / 'cache', ROOT / 'cache/tmp'):
        contained(ROOT, folder)
    run_path = None
    try:
        if text_mode:
            text, digest = read_text_source(source)
            segments = text_segments(text)
            audio_metrics = None
        else:
            digest = sha256_file(source, MAX_AUDIO_BYTES)
        run_path = new_run(VAULT, args.title)
        marker = run_path / 'НЕ ЗАВЕРШЕНО.md'
        write_new(marker, '# Не завершено\n\nЭто частичный результат. Итоговые заметки ещё не подтверждены.\n')
        print('Output:', run_path, flush=True)
        if not text_mode:
            from asr_profiles import profile_config
            config = profile_config(args.asr_profile)
            print(f'Распознавание русского аудио: {args.asr_profile} / {config["device"]} / {config["compute_type"]}; без fallback...', flush=True)
            remaining = args.deadline - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError('Deadline исчерпан до запуска ASR')
            result = call_worker('audio', source, args.threads, remaining, asr_profile=args.asr_profile)
            if sha256_file(source, MAX_AUDIO_BYTES) != digest:
                raise ValueError('Аудио изменилось во время обработки; результат отклонён')
            segments, audio_metrics = result['segments'], result['metrics']
        write_transcript(run_path, VAULT, segments, str(source), digest)
        remaining = args.deadline - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('Deadline исчерпан; расшифровка сохранена, заметки не созданы')
        print('Пересказ и контекстные заметки: local Qwen CPU...', flush=True)
        result = call_worker('notes', run_path / 'segments.json', args.threads, remaining)
        metrics = dict(protocol=PROTOCOL, status='complete', source=str(source), source_sha256=digest,
                       source_mode=args.mode, audio=audio_metrics, notes=result['metrics'],
                       end_to_end_seconds=round(time.monotonic() - started, 3),
                       latency_definition='file validation + cold workers + inference, before Markdown publication',
                       note_style='AI-generated draft recap/context; citations are traceability, not verified factuality')
        write_notes(run_path, VAULT, segments, result['notes'], metrics)
        marker.unlink()
        print('Готово:', run_path / 'Заметки.md', flush=True)
        print(f'Время: {time.monotonic() - started:.2f} s; частей пересказа: {len(result["notes"]["parts"])}', flush=True)
        return 0
    except BaseException as error:
        if run_path is not None:
            write_new(run_path / 'Ошибка.txt', f'{type(error).__name__}: {error}\n')
        raise


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        from launch_menu import configure
        argv = configure()
        if argv is None:
            return 0
    if argv and argv[0] == '_worker':
        return worker(argv[1])
    if argv and argv[0] == '_mic_worker':
        from mic_mode import worker as mic_worker, publish
        try:
            return mic_worker(argv[1])
        except Exception as error:
            job = contained(ROOT / 'state/jobs', Path(argv[1]).absolute())
            publish(job / 'error.json', dict(protocol=PROTOCOL, id=job.name,
                                            error=f'{type(error).__name__}: {error}'[:3000]))
            raise
    parser = argparse.ArgumentParser(description='Локальные русские заметки: text/audio из файла, mic или system WASAPI loopback. Provisioning: setup.cmd')
    parser.add_argument('mode', choices=['text', 'audio', 'mic', 'system'])
    parser.add_argument('input', nargs='?', help='Путь к UTF-8 тексту или аудио; для mic/system не указывается')
    parser.add_argument('--title', default='Обсуждение', help='До 32 безопасных символов, только для новой папки')
    parser.add_argument('--device', choices=['cpu', 'cuda'], help='ASR: cpu явно выбирает small-cpu, cuda — gigaam-v4-gpu trial; text только cpu. Конфликт с профилем — ошибка')
    parser.add_argument('--asr-profile', choices=['gigaam-v4-gpu', 'large-v3-gpu', 'small-cpu'], help='audio/mic/system: по умолчанию gigaam-v4-gpu — native streaming CUDA trial; large-v3-gpu / small-cpu сохранены; без автоматического fallback')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--deadline', type=float, default=1800, help='Файлы: общий бюджет; mic/system: загрузка/каждый live chunk, затем отдельный бюджет drain+notes после стопа')
    parser.add_argument('--list-mics', action='store_true', help='mic: перечислить input устройства без записи')
    parser.add_argument('--mic-index', type=int, help='mic: индекс input устройства; по умолчанию default input, не loopback')
    parser.add_argument('--max-seconds', type=float, default=3600, help='mic/system: максимум записи 1–14400 s, дополнительно максимум 1 GiB WAV')
    parser.add_argument('--list-outputs', action='store_true', help='system: WASAPI render outputs без открытия streams')
    parser.add_argument('--output-index', type=int, help='system: render endpoint из --list-outputs; по умолчанию default WASAPI output')
    parser.add_argument('--consent-system-audio', action='store_true', help='Явное согласие: system записывает ВЕСЬ звук выбранного output, не только Zoom/Meet; микрофон не открывается')
    args = parser.parse_args(argv)
    from asr_profiles import resolve_profile
    try:
        args.asr_profile, args.device = resolve_profile(args.mode, args.asr_profile, args.device)
    except ValueError as error:
        parser.error(str(error))
    if args.mode not in ('mic', 'system') and not args.input:
        parser.error('Для text/audio требуется путь input')
    if args.mode in ('mic', 'system') and args.input:
        parser.error('mic/system: файловый input не указывается')
    if args.mode != 'mic' and (args.list_mics or args.mic_index is not None):
        parser.error('--list-mics / --mic-index доступны только в mic')
    if args.mode != 'system' and (args.list_outputs or args.output_index is not None or args.consent_system_audio):
        parser.error('--list-outputs / --output-index / --consent-system-audio доступны только в system')
    try:
        lock = contained(ROOT, ROOT / 'state/activity.lock')
        lock.parent.mkdir(parents=True, exist_ok=True)
        try:
            with lock.open('x') as f:
                f.write(json.dumps({'pid': os.getpid(), 'activity': 'inference'}))
        except FileExistsError:
            raise ValueError('Уже идёт установка или обработка. Если процесс аварийно завершился, проверьте владельца state/activity.lock перед явным удалением.')
        try:
            return run(args)
        finally:
            lock.unlink()
    except KeyboardInterrupt:
        print('Отменено. Собственный worker завершён; частичные результаты отмечены.', file=sys.stderr)
        return 130
    except Exception as error:
        print(f'Ошибка: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    raise SystemExit(main())

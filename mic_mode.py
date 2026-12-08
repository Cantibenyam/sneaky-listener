"""Bounded capture controller and resident selected ASR worker. No public synthetic CLI."""
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import wave
from pathlib import Path
from notes_core import (MAX_AUDIO_BYTES, MAX_AUDIO_SECONDS, MAX_SEGMENTS, MAX_TEXT_CHARS,
                        contained, new_run, safe_name, sha256_file, split_text, stamp,
                        write_new, write_notes, write_transcript)

CHUNK_SECONDS = 8
BACKLOG_SECONDS = 32
CAPTURE_BLOCK_SECONDS = 0.1
CAPTURE_QUEUE_BLOCKS = 40
PROTOCOL = 1
MAX_MESSAGE = 16 * 1024**2


def publish(path, value):
    temporary = path.with_suffix('.tmp')
    write_new(temporary, json.dumps(value, ensure_ascii=False))
    temporary.rename(path)


def read_message(path, maximum=MAX_MESSAGE):
    for attempt in range(21):
        try:
            with path.open('rb') as source:
                raw = source.read(maximum + 1)
            break
        except PermissionError:
            if attempt == 20:
                raise
            time.sleep(0.01)  # bounded Windows scanner/share-lock retry; malformed content is never retried
    if len(raw) > maximum:
        raise ValueError('Слишком большое сообщение mic worker')
    return json.loads(raw)


def input_devices():
    import sounddevice as sd
    default = sd.default.device[0]
    devices = [(i, d) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]
    if not devices:
        raise ValueError('Входные устройства не найдены; микрофон не включён')
    for index, device in devices:
        print(f'{index}: {device["name"]} | {device["default_samplerate"]:g} Hz'
              + (' [default input]' if index == default else ''))
    return 0


class Microphone:
    """Construction queries/checks settings only; start is the sole activation point."""
    def __init__(self, index=None):
        import sounddevice as sd
        self.sd, self.stream = sd, None
        self.index = sd.default.device[0] if index is None else index
        if self.index < 0:
            raise ValueError('Нет default input microphone; используйте --list-mics / --mic-index')
        info = sd.query_devices(self.index, 'input')
        self.name = info['name']
        if any(word in self.name.casefold() for word in ('loopback', 'stereo mix', 'what u hear', 'стерео микшер')):
            raise ValueError('Loopback/микшер не разрешён: выберите входной микрофон')
        rates = list(dict.fromkeys([int(info['default_samplerate']), 48000, 44100, 16000]))
        self.rate = None
        for rate in rates:
            if not 8000 <= rate <= 192000:
                continue
            try:
                sd.check_input_settings(device=self.index, channels=1, dtype='int16', samplerate=rate)
                self.rate = rate
                break
            except sd.PortAudioError:
                pass
        if self.rate is None:
            raise ValueError('Микрофон не поддерживает mono PCM16 на разрешённых частотах')

    def start(self, receive):
        def callback(data, frames, timing, status):
            if not receive(data, str(status) if status else None):
                raise self.sd.CallbackStop
        self.stream = self.sd.RawInputStream(device=self.index, samplerate=self.rate, channels=1,
                                              dtype='int16', blocksize=int(self.rate * CAPTURE_BLOCK_SECONDS),
                                              callback=callback)
        self.stream.start()

    @property
    def active(self):
        return self.stream is not None and self.stream.active

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop(ignore_errors=False)
            finally:
                self.stream.close(ignore_errors=False)


def resample_pcm(data, rate):
    """Bounded mono PCM16 -> mono float32 16 kHz, including filter tail."""
    import av
    import numpy as np
    if not 8000 <= rate <= 192000 or len(data) % 2 or len(data) > rate * 2 * CHUNK_SECONDS:
        raise ValueError('Неверный mic PCM chunk')
    frame = av.AudioFrame.from_ndarray(np.frombuffer(data, dtype='<i2').reshape(1, -1), format='s16', layout='mono')
    frame.sample_rate = rate
    converter = av.AudioResampler(format='fltp', layout='mono', rate=16000)
    frames = converter.resample(frame) + converter.resample(None)
    return np.concatenate([f.to_ndarray().reshape(-1) for f in frames]) if frames else np.empty(0, dtype=np.float32)


class ResidentASR:
    def __init__(self, threads, asr_profile='small-cpu'):
        self.native_stream = None
        if asr_profile == 'gigaam-v4-gpu':
            from gigaam_adapter import GigaAMPcmResident
            self.native_stream = GigaAMPcmResident(threads)
            self.metrics = self.native_stream.metrics
            self.metrics.update(chunk_seconds=1, sample_rate=16000, channels=1, language='ru/en')
            return
        from asr_profiles import load_asr
        self.model, self.metrics = load_asr(threads, asr_profile)
        self.metrics.update(chunk_seconds=CHUNK_SECONDS, sample_rate=16000, channels=1, language='ru')

    def finish(self):
        return self.native_stream.finish() if self.native_stream is not None else []

    def transcribe(self, pcm, rate, offset):
        if getattr(self, 'native_stream', None) is not None:
            return self.native_stream.transcribe(pcm, rate, offset)
        audio = resample_pcm(pcm, rate)
        # Exact digital silence never reaches the decoder; VAD also filters non-speech.
        if not audio.size or not audio.any():
            return []
        iterator, _ = self.model.transcribe(audio, language='ru', task='transcribe', beam_size=self.metrics['beam_size'],
                                            condition_on_previous_text=False, vad_filter=True,
                                            word_timestamps=False, hallucination_silence_threshold=2.0)
        rows, chars = [], 0
        for segment in iterator:
            text = segment.text.strip()
            chars += len(text)
            if chars > MAX_TEXT_CHARS:
                raise ValueError('Слишком большой ASR chunk transcript')
            for piece in split_text(text + '\n', 320) if text else []:
                if len(rows) >= MAX_SEGMENTS:
                    raise ValueError('Слишком много ASR segments')
                duration = len(pcm) / (rate * 2)
                start = max(0.0, min(duration, float(segment.start)))
                end = max(start, min(duration, float(segment.end)))
                rows.append(dict(text=piece, start=round(offset + start, 3), end=round(offset + end, 3)))
        return rows


def worker(job_path):
    import meeting_notes as cli
    from local_inference import offline_environment
    offline_environment()
    job = contained(cli.ROOT / 'state/jobs', Path(job_path).absolute())
    config = read_message(job / 'config.json', 4096)
    if config['protocol'] != PROTOCOL or config['id'] != job.name or not 1 <= config['threads'] <= 16:
        raise ValueError('Несовместимый mic worker config')
    source = contained(cli.VAULT, Path(config['source']))
    rate = config['rate']
    names = {'mic': 'Микрофон.wav', 'system': 'Компьютер.wav'}
    if source.name != names.get(config.get('source_mode', 'mic')) or not 8000 <= rate <= 192000:
        raise ValueError('Неверный источник capture worker')
    model = ResidentASR(config['threads'], config['asr_profile'])
    publish(job / 'ready.json', dict(protocol=PROTOCOL, id=job.name, metrics=model.metrics))
    sequence, expected_start = 0, 0
    while True:
        path = job / 'input.json'
        if not path.exists():
            time.sleep(0.02)
            continue
        request = read_message(path, 4096)
        path.unlink()
        sequence += 1
        final = request.get('final', False)
        if (request['protocol'] != PROTOCOL or request['id'] != job.name or request['seq'] != sequence
                or type(request['start']) is not int or request['start'] != expected_start
                or type(final) is not bool or (final and config['asr_profile'] != 'gigaam-v4-gpu')
                or type(request['count']) is not int
                or not (request['count'] == 0 if final else 1 <= request['count'] <= rate * CHUNK_SECONDS)
                or request['start'] + request['count'] > min(MAX_AUDIO_SECONDS * rate, MAX_AUDIO_BYTES // 2)):
            raise ValueError('Несовместимый/повторный mic chunk')
        started = time.monotonic()
        if final:
            rows = model.finish()
            publish(job / 'output.json', dict(protocol=PROTOCOL, id=job.name, seq=sequence, segments=rows,
                                               final=True, metrics=model.metrics,
                                               seconds=round(time.monotonic() - started, 3)))
            return 0
        with wave.open(str(source), 'rb') as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != rate:
                raise ValueError('Mic WAV format mismatch')
            wav.setpos(request['start'])
            pcm = wav.readframes(request['count'])
        if len(pcm) != request['count'] * 2:
            raise ValueError('Оборванный mic chunk')
        rows = model.transcribe(pcm, rate, request['start'] / rate)
        expected_start += request['count']
        publish(job / 'output.json', dict(protocol=PROTOCOL, id=job.name, seq=sequence, segments=rows,
                                           seconds=round(time.monotonic() - started, 3)))


class MicWorker:
    """Single in-flight file mailbox; audio stays in the recovery WAV, not an IPC queue."""
    def __init__(self, source, rate, threads, timeout, asr_profile='small-cpu'):
        import meeting_notes as cli
        from asr_profiles import profile_config
        profile_config(asr_profile)
        self.timeout, self.pending, self.seq = timeout, None, 0
        self.job = contained(cli.ROOT, cli.ROOT / 'state/jobs' / uuid.uuid4().hex)
        self.job.mkdir(parents=True)
        mode = {'Микрофон.wav': 'mic', 'Компьютер.wav': 'system'}.get(source.name)
        publish(self.job / 'config.json', dict(protocol=PROTOCOL, id=self.job.name, source=str(source),
                                               source_mode=mode, rate=rate, threads=threads, asr_profile=asr_profile))
        self.log_bytes = 0
        self.log_error = None
        self.reader = None
        self.process = None
        self.job_owner = None
        self.native_streaming = asr_profile == 'gigaam-v4-gpu'
        self.finished = False
        env = dict(os.environ, PYTHONIOENCODING='utf-8', HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                   TEMP=str(cli.ROOT / 'cache/tmp'), TMP=str(cli.ROOT / 'cache/tmp'))
        Path(env['TEMP']).mkdir(parents=True, exist_ok=True)
        try:
            options = dict(cwd=cli.ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                           | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0))
            if self.native_streaming:
                from gigaam_adapter import worker_python
                from gigaam_process import spawn
                self.process, self.job_owner = spawn([worker_python(), str(cli.ROOT / 'meeting_notes.py'), '_mic_worker', str(self.job)], **options)
            else:
                self.process = subprocess.Popen([sys.executable, str(cli.ROOT / 'meeting_notes.py'), '_mic_worker', str(self.job)], **options)
            self.reader = threading.Thread(target=self._log, daemon=True)
            self.reader.start()
            until = time.monotonic() + timeout
            while not (self.job / 'ready.json').exists():
                self._alive()
                if time.monotonic() >= until:
                    raise TimeoutError('Deadline загрузки mic ASR; микрофон не включён')
                time.sleep(0.02)
            ready = read_message(self.job / 'ready.json')
            self._identity(ready)
            self.metrics = ready['metrics']
            from asr_profiles import validate_asr_selection
            validate_asr_selection(self.metrics, asr_profile)
        except BaseException:
            self.close()
            raise

    def _log(self):
        try:
            with (self.job / 'stderr.log').open('xb') as output:
                while True:
                    data = self.process.stderr.read(4096)
                    if not data:
                        break
                    output.write(data[:max(0, 256 * 1024 - self.log_bytes)])
                    self.log_bytes += len(data)
        except Exception as error:
            self.log_error = str(error)
        finally:
            self.process.stderr.close()

    def _alive(self):
        if self.process.poll() is not None:
            detail = ''
            if (self.job / 'error.json').exists():
                error = read_message(self.job / 'error.json', 16384)
                self._identity(error)
                detail = str(error.get('error', ''))[:3000] + '; '
            raise RuntimeError(f'ASR завершился (exit={self.process.returncode}); {detail}диагностика: {self.job}')

    def _identity(self, value):
        if value.get('protocol') != PROTOCOL or value.get('id') != self.job.name:
            raise ValueError('Устаревший/несовместимый mic worker result')

    def submit(self, start, count):
        if self.pending is not None:
            raise RuntimeError('Mic worker busy')
        self.seq += 1
        publish(self.job / 'input.json', dict(protocol=PROTOCOL, id=self.job.name, seq=self.seq, start=start, count=count))
        self.pending = (start, count, time.monotonic())

    def finish(self, start):
        if self.pending is not None:
            raise RuntimeError('Mic worker busy at flush')
        self.seq += 1
        publish(self.job / 'input.json', dict(protocol=PROTOCOL, id=self.job.name, seq=self.seq,
                                              start=start, count=0, final=True))
        self.pending = (start, 0, time.monotonic())

    def poll(self):
        if self.pending is None:
            self._alive()
            return None
        path = self.job / 'output.json'
        if not path.exists():
            self._alive()
            if time.monotonic() - self.pending[2] >= self.timeout:
                raise TimeoutError('Deadline одного mic ASR chunk; WAV и incremental transcript сохранены')
            return None
        value = read_message(path)
        self._identity(value)
        if value.get('seq') != self.seq:
            raise ValueError('Повторный mic ASR result')
        if self.pending[1] == 0:
            if value.get('final') is not True:
                raise ValueError('Native GigaAM flush not acknowledged')
            self.finished = True
            self.metrics.update(value['metrics'])
        elif value.get('final'):
            raise ValueError('Unexpected native flush result')
        path.unlink()
        self.pending = None
        return value

    def close(self):
        if getattr(self, 'closed', False):
            return
        # Also protects cleanup when cancellation occurs inside this constructor, before admission.
        previous_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            job_owner = getattr(self, 'job_owner', None)
            if job_owner is not None:
                if self.finished:
                    try:
                        self.process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                job_owner.close(self.process)  # confirms ZERO active Job descendants, not just redirector exit
            elif self.process is not None and self.process.poll() is None:
                self.process.kill()  # legacy Whisper path retained
                self.process.wait(timeout=15)
            if self.reader is not None:
                self.reader.join(timeout=5)
                if self.reader.is_alive() or self.log_error:
                    raise RuntimeError('Mic worker diagnostics cleanup unconfirmed')
            publish(self.job / 'status.json', dict(protocol=PROTOCOL, id=self.job.name, status='stopped',
                                                   exit=self.process.returncode if self.process else None,
                                                   stderr_bytes=self.log_bytes, stderr_truncated=self.log_bytes > 256 * 1024,
                                                   job_descendants_quiescent=job_owner.closed if job_owner is not None else None,
                                                   native_flushed=getattr(self, 'finished', False)))
            for stem in ('input', 'output', 'config', 'ready'):
                for suffix in ('.json', '.tmp'):
                    (self.job / (stem + suffix)).unlink(missing_ok=True)
            self.closed = True
        finally:
            signal.signal(signal.SIGINT, previous_handler)


def run_mic(args, *, capture_factory=Microphone, worker_factory=MicWorker, notes_worker=None, source_mode='mic'):
    """Shared bounded controller. System mode spools lag to disk; mic retains its 32s limit."""
    if source_mode not in ('mic', 'system'):
        raise ValueError('Unknown capture source mode')
    system = source_mode == 'system'
    label = 'output WASAPI' if system else 'микрофон'
    started = time.monotonic()
    import meeting_notes as cli
    from local_inference import verify_assets
    from asr_profiles import profile_config, resolve_profile
    asr_profile, _ = resolve_profile(source_mode, getattr(args, 'asr_profile', None), getattr(args, 'device', None))
    config = profile_config(asr_profile)
    native_streaming = asr_profile == 'gigaam-v4-gpu'
    packet_seconds = 1 if native_streaming else CHUNK_SECONDS
    safe_name(args.title)
    if (len(args.title) > 32 or not 1 <= args.threads <= 16 or not 1 <= args.deadline <= 86400
            or not 1 <= args.max_seconds <= MAX_AUDIO_SECONDS):
        raise ValueError('title <=32; threads 1–16; deadline 1–86400; max-seconds 1–14400')
    for folder in (cli.VAULT, cli.ROOT / 'state', cli.ROOT / 'cache', cli.ROOT / 'cache/tmp'):
        contained(cli.ROOT, folder)
    print(f'Проверка локальных моделей; {label} ещё НЕ включён...', flush=True)
    verify_assets(config['group'])
    verify_assets('qwen')
    capture = capture_factory(args.output_index if system else args.mic_index)  # query-only; no retained context
    rate = capture.rate
    if not 8000 <= rate <= 192000:
        raise ValueError('Недопустимая частота микрофона')
    maximum = min(int(args.max_seconds * rate), (MAX_AUDIO_BYTES - 44) // 2)
    required_disk = maximum * 2 + 64 * 1024**2
    if shutil.disk_usage(cli.ROOT).free < required_disk:
        raise ValueError(f'Недостаточно места: требуется {required_disk} байт для записи и запаса')
    path = new_run(cli.VAULT, args.title)
    marker = path / 'НЕ ЗАВЕРШЕНО.md'
    write_new(marker, '# Не завершено\n\nЗапись/обработка ещё не завершена. WAV и live.jsonl — данные для восстановления.\n')
    audio = path / ('Компьютер.wav' if system else 'Микрофон.wav')
    if system:
        write_new(path / 'capture.json', json.dumps(dict(source_mode=source_mode,
                  source_identity=capture.identity, max_seconds=args.max_seconds, max_wav_bytes=MAX_AUDIO_BYTES,
                  consent_system_audio=True), ensure_ascii=False, indent=2))
    print('Новая папка:', path, flush=True)
    state = {'phase': 'preflight', 'stop': False, 'limit': False}
    def interrupt(signum, frame):
        if state['phase'] == 'recording' and not state['stop']:
            state['stop'] = True
        else:
            raise KeyboardInterrupt
    old_handler = signal.signal(signal.SIGINT, interrupt)
    incoming = queue.Queue(maxsize=CAPTURE_QUEUE_BLOCKS)
    issues = []
    admitted = 0
    def issue(message):
        if not issues:
            issues.append(message)
    def receive(data, status=None):
        nonlocal admitted
        if state['stop'] or issues:
            return False
        if len(data) % 2 or not 0 < len(data) <= int(rate * CAPTURE_BLOCK_SECONDS) * 2:
            issue('Неверный/слишком большой capture block; запись частичная')
            return False
        count = min(len(data) // 2, maximum - admitted)
        try:
            incoming.put_nowait(bytes(data[:count * 2]))
            admitted += count
            if admitted >= maximum:
                state['limit'], state['stop'] = True, True
        except queue.Full:
            issue('Переполнение capture queue: часть аудио НЕ сохранена; запись остановлена, результат частичный')
        if status:
            issue(f'Ошибка {label}/потеря samples: ' + str(status)[:500])
        return not issues and not state['stop']
    asr, wav, raw, live = None, None, None, None
    capture_open = False
    segments, chars, written, submitted, processed = [], 0, 0, 0, 0
    timings = []
    lag_warned = False
    def save_block(data):
        nonlocal written
        keep = min(len(data) // 2, maximum - written)
        if keep:
            wav.writeframes(data[:keep * 2])  # patches header after every block for crash recovery
            raw.flush()
            written += keep
        if written >= maximum:
            state['stop'] = True
    try:
        raw = audio.open('xb')
        wav = wave.open(raw, 'wb')
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b'')
        raw.flush()
        live = (path / 'live.jsonl').open('x', encoding='utf-8')
        print(f'ASR: {asr_profile} / {config["device"]} / {config["compute_type"]}; без автоматического fallback.', flush=True)
        asr = worker_factory(audio, rate, args.threads, args.deadline, asr_profile=asr_profile)
        def accept_result():
            nonlocal chars, processed
            value = asr.poll()
            if value is None:
                return
            rows = value.get('segments')
            if not isinstance(rows, list) or len(rows) > MAX_SEGMENTS:
                raise ValueError('Неверный mic transcript result')
            for row in rows:
                text, start, end = row['text'], row['start'], row['end']
                if (not isinstance(text, str) or not text.strip() or len(text) > 320
                        or not all(type(v) in (int, float) and math.isfinite(v) for v in (start, end))
                        or not ((segments[-1]['end'] if segments else 0) if native_streaming else processed / rate)
                        <= start <= end <= submitted / rate + 0.002):
                    raise ValueError('Неверный текст/время mic segment')
                chars += len(text)
                if chars > MAX_TEXT_CHARS or len(segments) >= MAX_SEGMENTS:
                    raise ValueError('Превышен предел расшифровки; данные сохранены, ничего не обрезано молча')
                segment = dict(id=len(segments) + 1, text=text, start=start, end=end)
                live.write(json.dumps(segment, ensure_ascii=False) + '\n')
                live.flush()
                segments.append(segment)
                print(f'[{stamp(start)}–{stamp(end)}] {text.strip()}', flush=True)
            processed = submitted
            timings.append(value.get('seconds'))
        def submit_available(final=False):
            nonlocal submitted
            if asr.pending is None and written > submitted and (final or written - submitted >= rate * packet_seconds):
                count = min(rate * packet_seconds, written - submitted)
                asr.submit(submitted, count)
                submitted += count
        state['phase'] = 'recording'
        capture_open = True  # start can fail after allocating a native stream
        capture.start(receive)
        scope = 'Весь звук выбранного output; без открытия микрофона.' if system else 'Только input, без loopback.'
        print(f'ЗАПИСЬ: {capture.name}; mono PCM16 {rate} Hz. {scope}\n'
              'Ctrl+C: остановить запись → дописать очередь → создать заметки. Ещё Ctrl+C: отмена.\n'
              + ('GigaAM: native stateful stream, packets 1s / context 160ms; completed words + final flush.\n'
                 'Времена — приблизительная сетка encoder, не точное выравнивание слов.' if native_streaming else
                 'Whisper: независимые блоки по 8 секунд; обработка может отставать, live — не гарантия скорости.'), flush=True)
        recording_started = time.monotonic()
        try:
            while not state['stop'] and not issues:
                try:
                    save_block(incoming.get(timeout=0.05))
                except queue.Empty:
                    pass
                accept_result()
                submit_available()
                if written - processed >= rate * BACKLOG_SECONDS:
                    if not system:
                        issue('ASR отстаёт на 32 секунды: запись остановлена без удаления сохранённого WAV; результат частичный')
                    elif not lag_warned:
                        print('ASR отстаёт: аудио сохраняется в ограниченный WAV, текст задержан. '
                              'После стопа потребуется дождаться обработки; --deadline ограничивает drain+notes.', flush=True)
                        lag_warned = True
                if not capture.active and not state['stop'] and not issues:
                    issue(f'{label} отключился/stream неактивен; запись частичная')
                if time.monotonic() - recording_started >= args.max_seconds:
                    state['limit'], state['stop'] = True, True
        finally:
            state['phase'] = 'draining'
            try:
                capture.stop()
            except Exception as error:
                issue(f'Ошибка остановки/закрытия {label}: {type(error).__name__}: {error}')
            capture_open = False
        print('ЗАПИСЬ ОСТАНОВЛЕНА. Сохраняю принятые блоки и распознаю остаток; Ctrl+C отменяет обработку.', flush=True)
        if state['limit']:
            print('Достигнут явный предел длительности/размера записи; дальнейшее аудио не захватывается.', flush=True)
        if issues:
            print('ЧАСТИЧНАЯ ЗАПИСЬ: ' + issues[0], file=sys.stderr, flush=True)
        drain_until = time.monotonic() + args.deadline
        while not incoming.empty():
            save_block(incoming.get_nowait())
        wav.close()
        wav = None
        raw.close()
        raw = None
        while processed < written:
            if time.monotonic() >= drain_until:
                raise TimeoutError('Deadline после остановки: WAV/live.jsonl сохранены, заметки не созданы')
            accept_result()
            submit_available(final=True)
            time.sleep(0.02)
        if native_streaming:
            asr.finish(submitted)
            while asr.pending is not None:
                if time.monotonic() >= drain_until:
                    raise TimeoutError('Deadline native GigaAM final flush; WAV/live.jsonl сохранены')
                accept_result()
                time.sleep(0.02)
        asr_metrics = dict(asr.metrics, input_rate=rate, input_channels=1, captured_seconds=written / rate,
                           chunk_timings=timings, chunks=len(timings))
        asr.close()
        if native_streaming:
            # Persist recognizer identity/tail accounting even if subsequent notes fail or are cancelled.
            asr_metrics['job_descendants_quiescent'] = asr.job_owner.closed
            write_new(path / 'asr.json', json.dumps(asr_metrics, ensure_ascii=False, indent=2))
        asr = None
        live.close()
        live = None
        digest = sha256_file(audio, MAX_AUDIO_BYTES)
        if segments:
            write_transcript(path, cli.VAULT, segments, str(audio), digest)
        if issues:
            raise RuntimeError(issues[0] + '. Итоговые заметки не опубликованы; сохранённое аудио можно обработать командой audio.')
        if not segments:
            raise ValueError('Речь не обнаружена. WAV сохранён; заметки по тишине не создаются.')
        remaining = drain_until - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Deadline исчерпан до заметок; расшифровка сохранена')
        state['phase'] = 'notes'
        print('Пересказ и контекстные заметки: local Qwen CPU... Ctrl+C отменяет, WAV/текст остаются.', flush=True)
        result = (notes_worker or cli.call_worker)('notes', path / 'segments.json', args.threads, remaining)
        metrics = dict(protocol=PROTOCOL, status='complete', source=str(audio), source_sha256=digest,
                       source_mode=source_mode, audio=asr_metrics, notes=result['metrics'],
                       end_to_end_seconds=round(time.monotonic() - started, 3),
                       latency_definition='preflight/load + capture + drain + notes; not a real-time latency guarantee',
                       deadline_definition='startup / each live ASR chunk; separate shared drain+notes budget after stop',
                       note_style='AI-generated draft recap/context; citations are traceability, not verified factuality')
        if system:
            metrics['source_identity'] = capture.identity
            metrics['backlog_policy'] = 'bounded recovery WAV; one in-flight chunk; delayed ASR does not trigger mic 32s stop'
        write_notes(path, cli.VAULT, segments, result['notes'], metrics)
        marker.unlink()
        print('Готово:', path / 'Заметки.md', flush=True)
        return 0
    except BaseException as error:
        write_new(path / 'Ошибка.txt', f'{type(error).__name__}: {error}\n' + ('\n'.join(issues)))
        print('НЕ ЗАВЕРШЕНО. Данные для восстановления:', path, file=sys.stderr, flush=True)
        raise
    finally:
        # A second Ctrl+C cancels inference, but never interrupts essential owned cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            try:
                if capture_open:
                    capture.stop()
            finally:
                try:
                    try:
                        if wav is not None:
                            # Even a worker error/second cancel must retain callback blocks already admitted.
                            while not incoming.empty():
                                save_block(incoming.get_nowait())
                    finally:
                        try:
                            if wav is not None:
                                wav.close()
                        finally:
                            if raw is not None:
                                raw.close()
                            if live is not None:
                                live.close()
                finally:
                    if asr is not None:
                        asr.close()
        finally:
            signal.signal(signal.SIGINT, old_handler)

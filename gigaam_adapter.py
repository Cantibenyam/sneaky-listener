"""Pinned offline native GigaAM-v4 RNN-T streaming adapter, CUDA only.
No AutoModel, trust_remote_code, checkpoint pickle, external ffmpeg or downloads.
"""
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
from notes_core import MAX_SEGMENTS, MAX_TEXT_CHARS, contained, sha256_file
ROOT = Path(__file__).resolve().parent
PROFILE = 'gigaam-v4-gpu'
COMPUTE = 'float16_encoder_float32_heads'
PACKET_SECONDS = 1
MAX_STREAM_TOKENS = 250000


def verify_assets():
    rows = json.loads((ROOT / 'gigaam-model-lock.json').read_text(encoding='utf-8'))
    if len(rows) != 7:
        raise ValueError('Incomplete GigaAM asset lock')
    for row in rows:
        path = contained(ROOT, ROOT / row['file'])
        if not path.is_file() or path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
            raise ValueError('Missing/corrupt GigaAM asset: ' + row['file'] + '; run setup-gigaam.cmd explicitly; no download/fallback')
    return {row['file']: row['sha256'] for row in rows}


def worker_python():
    path = contained(ROOT, ROOT / '.venv-gigaam/Scripts/python.exe')
    if not path.is_file():
        raise ValueError('Missing GigaAM venv; run setup-gigaam.cmd explicitly; no fallback')
    return str(path)


def verify_runtime():
    if Path(sys.prefix).resolve() != (ROOT / '.venv-gigaam').resolve():
        raise ValueError('GigaAM requires its separate pinned .venv-gigaam; no original-venv imports/fallback')
    rows = json.loads((ROOT / 'gigaam-runtime-lock.json').read_text(encoding='utf-8'))
    for row in rows:
        if importlib.metadata.version(row['name']) != row['version']:
            raise ValueError('Wrong GigaAM runtime: ' + row['name'])
    for row in json.loads((ROOT / 'gigaam-native-lock.json').read_text(encoding='utf-8')):
        path = contained(ROOT, ROOT / row['file'])
        if not path.is_file() or path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
            raise ValueError('Missing/corrupt GigaAM native DLL: ' + row['file'])
    return {row['name']: row['version'] for row in rows}


def loaded_native_paths():
    import ctypes
    from ctypes import wintypes as W
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    api.GetModuleHandleW.argtypes = [W.LPCWSTR]
    api.GetModuleHandleW.restype = W.HMODULE
    api.GetModuleFileNameW.argtypes = [W.HMODULE, W.LPWSTR, W.DWORD]
    api.GetModuleFileNameW.restype = W.DWORD
    result = {}
    for row in json.loads((ROOT / 'gigaam-native-lock.json').read_text(encoding='utf-8')):
        expected = contained(ROOT, ROOT / row['file'])
        handle = api.GetModuleHandleW(expected.name)
        buffer = ctypes.create_unicode_buffer(32768)
        if not handle or not api.GetModuleFileNameW(handle, buffer, len(buffer)):
            raise ValueError('GigaAM native DLL not loaded: ' + expected.name)
        if Path(buffer.value).resolve() != expected.resolve():
            raise ValueError('GigaAM native DLL loaded from unapproved path: ' + expected.name)
        result[row['file']] = row['sha256']
    return result


class GigaAMResident:
    """One native encoder+RNNT predictor state per source. Completed-word deltas only.
    Native times are encoder emission-grid estimates, NOT forced word alignment.
    """
    def __init__(self, threads):
        started = time.monotonic()
        identity = verify_assets()
        versions = verify_runtime()
        import torch
        self.torch = torch
        torch.set_num_threads(threads)
        if not torch.cuda.is_available():
            raise RuntimeError('GigaAM CUDA unavailable; capture NOT admitted; no CPU fallback')
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        directory = ROOT / 'models/gigaam-v4'
        spec = importlib.util.spec_from_file_location('_vetted_gigaam_v4', directory / 'modeling_gigaam.py')
        source = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = source
        spec.loader.exec_module(source)
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        cfg = json.loads((directory / 'config.json').read_text(encoding='utf-8'))['cfg']
        for name in ('e2e', 'raw'):
            cfg['decodings'][name]['model_path'] = str(directory / (name + '_tokenizer.model'))
        cfg = OmegaConf.create(cfg)
        load_started = time.monotonic()
        self.model = source.GigaAMDualASR(cfg)
        weights = load_file(str(directory / 'model.safetensors'), device='cpu')
        # HF wrapper contributes only this fixed prefix; strict load rejects mismatched variants.
        if not weights or any(not key.startswith('model.') for key in weights):
            raise ValueError('Unexpected GigaAM safetensors keys')
        self.model.load_state_dict({key[len('model.'):]: value for key, value in weights.items()}, strict=True)
        del weights
        self.model.eval().to('cuda:0')
        self.model.encoder.half()
        self.model.preprocessor.float()
        self.model.heads.float()
        self.model.cfg.encoder_autocast_dtype = 'float16'
        parameters = {}
        for p in self.model.parameters():
            if p.device.type != 'cuda' or p.device.index != 0:
                raise ValueError('GigaAM parameter device differs; no fallback')
            key = str(p.device) + '/' + str(p.dtype)
            parameters[key] = parameters.get(key, 0) + p.numel()
        self.stream = source.GigaAMStreaming(self.model, future_context_ms=160, word_timestamps=True)
        self.encoder_observation = {}
        def observe(module, inputs, outputs):
            tensor = outputs[0]
            self.encoder_observation.update(device=str(tensor.device), dtype=str(tensor.dtype), shape=list(tensor.shape))
        self.encoder_hook = self.model.encoder.register_forward_hook(observe)
        load_seconds = time.monotonic() - load_started
        warm_started = time.monotonic()
        self.stream.transcribe_partial(torch.zeros(16000, dtype=torch.float32))
        self.stream.flush()
        torch.cuda.synchronize(0)
        if self.encoder_observation.get('device') != 'cuda:0':
            raise ValueError('Native GigaAM encoder did not execute on CUDA; capture NOT admitted')
        warm_seconds = time.monotonic() - warm_started
        native_paths = loaded_native_paths()
        self.stream.reset_state()
        self.samples, self.origin, self.last_end, self.chars = 0, 0.0, 0.0, 0
        self.has_signal, self.finished = False, False
        rows = json.loads((ROOT / 'gigaam-model-lock.json').read_text())
        weight_row = next(row for row in rows if row['file'].endswith('model.safetensors'))
        self.metrics = dict(asr_profile=PROFILE, device='cuda', device_index=[0], compute_type=COMPUTE,
                            actual_compute_type=COMPUTE, runtime='PyTorch ' + torch.__version__ + ' / torchaudio ' + versions['torchaudio'],
                            cuda_runtime=torch.version.cuda, cudnn_version=torch.backends.cudnn.version(),
                            gpu_name=torch.cuda.get_device_name(0), gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory,
                            model=identity, model_repo=weight_row['repo'], model_revision=weight_row['revision'],
                            model_sha256=weight_row['sha256'], runtime_versions=versions, parameters=parameters,
                            source_sha256=identity['models/gigaam-v4/modeling_gigaam.py'], native_dlls=native_paths,
                            actual_worker_pid=os.getpid(), threads=threads, fallback=False,
                            native_streaming=True, head='e2e', decoder='RNNT greedy, max_symbols_per_step=10',
                            future_context_ms=160, left_context_frames=32, packet_seconds=PACKET_SECONDS,
                            timestamp_basis='native encoder emission frame grid; approximate, not forced alignment',
                            publication='native completed-word deltas, no provisional text committed',
                            token_limit_per_head=MAX_STREAM_TOKENS, load_seconds=round(load_seconds,3),
                            warmup_encoder_seconds=round(warm_seconds,3),
                            preflight_load_seconds=round(time.monotonic()-started,3))
        self.update_metrics()

    def update_metrics(self):
        self.metrics.update(encoder_observation=dict(self.encoder_observation),
                            torch_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(0),
                            torch_peak_reserved_bytes=self.torch.cuda.max_memory_reserved(0))

    def _rows(self, value):
        # The native API returns NEW completed words, not cumulative strings.
        words = value['e2e'].words or []
        rows, text, start, end = [], '', None, None
        duration = self.samples / 16000
        def commit():
            if text:
                rows.append(dict(text=text + '\n', start=round(start,3), end=round(end,3)))
        for w in words:
            word = w.text.strip()
            if not word:
                continue
            if len(word) > 319 or not all(math.isfinite(v) for v in (w.start,w.end)):
                raise ValueError('Invalid native GigaAM word')
            a = min(duration, max(self.last_end, self.origin + w.start))
            b = min(duration, max(a, self.origin + w.end))
            if text and len(text) + 1 + len(word) > 319:
                commit()
                text, start = '', None
            if start is None:
                start = a
            text = text + ' ' + word if text else word
            end, self.last_end = b, b
            self.chars += len(word) + 1
        commit()
        if self.chars > MAX_TEXT_CHARS or len(rows) > MAX_SEGMENTS:
            raise ValueError('GigaAM transcript limit exceeded; no silent truncation')
        for state in self.stream.decoder_states.values():
            if len(state.tokens) > MAX_STREAM_TOKENS:
                raise ValueError('GigaAM native stream token limit exceeded; stop/save explicitly, no hidden reset')
        self.update_metrics()
        return rows

    def feed(self, audio):
        if self.finished:
            raise ValueError('GigaAM stream already flushed')
        if audio.ndim != 1 or len(audio) > 16000 * 8 or not self.torch.from_numpy(audio).isfinite().all():
            raise ValueError('Invalid/big GigaAM packet')
        self.samples += len(audio)
        if not self.has_signal and not audio.any():
            self.origin = self.samples / 16000
            return []
        self.has_signal = True
        value = self.stream.transcribe_partial(self.torch.from_numpy(audio.copy()))
        return self._rows(value)

    def finish(self):
        if self.finished:
            raise ValueError('GigaAM flush repeated')
        self.finished = True
        if not self.has_signal:
            self.update_metrics()
            return []
        return self._rows(self.stream.flush())


class GigaAMPcmResident:
    """Persistent PyAV resampler; its delayed PCM is fed before the native final flush."""
    def __init__(self, threads):
        self.native = GigaAMResident(threads)
        self.metrics = self.native.metrics
        self.converter, self.rate, self.input_samples = None, None, 0

    def transcribe(self, pcm, rate, offset):
        import av
        import numpy as np
        if (not 8000 <= rate <= 192000 or len(pcm) % 2 or not 0 < len(pcm) <= rate * 2 * 8
                or abs(offset - self.input_samples / rate) > 0.0001):
            raise ValueError('Invalid/discontinuous GigaAM PCM packet')
        if self.converter is None:
            self.rate = rate
            self.converter = av.AudioResampler(format='fltp', layout='mono', rate=16000)
        if self.rate != rate:
            raise ValueError('GigaAM stream sample rate changed')
        self.input_samples += len(pcm) // 2
        frame = av.AudioFrame.from_ndarray(np.frombuffer(pcm,dtype='<i2').reshape(1,-1), format='s16', layout='mono')
        frame.sample_rate = rate
        rows = []
        for output in self.converter.resample(frame):
            rows.extend(self.native.feed(output.to_ndarray().reshape(-1)))
        return rows

    def finish(self):
        rows = []
        if self.converter is not None:
            for frame in self.converter.resample(None):
                rows.extend(self.native.feed(frame.to_ndarray().reshape(-1)))
        rows.extend(self.native.finish())
        expected = round(self.input_samples * 16000 / self.rate) if self.rate else 0
        if abs(self.native.samples - expected) > 1:
            raise ValueError('GigaAM resampler lost tail samples')
        self.metrics.update(input_samples=self.input_samples, resampled_samples=self.native.samples,
                            resampler_tail_flushed=True, native_stream_flushed=True)
        return rows


def transcribe_file(path, threads):
    from local_inference import audio_batches
    start = time.monotonic()
    model = GigaAMResident(threads)
    infer_started = time.monotonic()
    segments, batches, packets = [], 0, 0
    def append(rows):
        for row in rows:
            if len(segments) >= MAX_SEGMENTS:
                raise ValueError('GigaAM segment limit exceeded')
            segments.append(dict(id=len(segments)+1, **row))
    for batch in audio_batches(path):
        batches += 1
        for at in range(0,len(batch),16000 * PACKET_SECONDS):
            append(model.feed(batch[at:at+16000 * PACKET_SECONDS]))
            packets += 1
    append(model.finish())
    model.torch.cuda.synchronize(0)
    model.update_metrics()
    if not segments:
        raise ValueError('Речь не обнаружена. Заметки по тишине не создаются.')
    metrics = dict(model.metrics, adapter_seconds=round(time.monotonic()-start,3),
                   transcription_seconds=round(time.monotonic()-infer_started,3),
                   audio_seconds=model.samples/16000, audio_chunks=batches, native_packets=packets,
                   sample_rate=16000, channels=1, format='float32', language='ru/en',
                   file_decode='incremental PyAV <=120s host batches, 1s native packets; explicit final flush')
    return segments, metrics

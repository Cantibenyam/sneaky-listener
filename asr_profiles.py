"""Fixed offline ASR profiles; no auto device selection or fallback."""
import ctypes
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
from notes_core import contained, sha256_file

ROOT = Path(__file__).resolve().parent
PROFILES = {
    'gigaam-v4-gpu': dict(group='gigaam-v4', device='cuda', compute_type='float16_encoder_float32_heads'),
    'large-v3-gpu': dict(group='whisper-large-v3', device='cuda', compute_type='int8_float16', beam_size=5),
    'small-cpu': dict(group='whisper', device='cpu', compute_type='int8', beam_size=3),
}
# Windows loader directory cookies and module handles must live as long as native inference.
_DLL_DIRECTORIES = []
_DLL_MODULES = []
_GPU_IDENTITY = None


def profile_config(profile):
    if profile not in PROFILES:
        raise ValueError('Unknown ASR profile; choose gigaam-v4-gpu, large-v3-gpu or small-cpu explicitly')
    return dict(PROFILES[profile])


def resolve_profile(mode, profile=None, device=None):
    if mode == 'text':
        if profile is not None or device not in (None, 'cpu'):
            raise ValueError('text uses Qwen CPU only; ASR profile / CUDA is not applicable')
        return None, 'cpu'
    selected = profile or ('small-cpu' if device == 'cpu' else 'gigaam-v4-gpu')
    config = profile_config(selected)
    if device is not None and device != config['device']:
        raise ValueError('Explicit --device conflicts with --asr-profile; no override or fallback')
    return selected, config['device']


def validate_asr_selection(metrics, profile):
    config = profile_config(profile)
    if (metrics.get('asr_profile') != profile or metrics.get('device') != config['device']
            or metrics.get('compute_type') != config['compute_type'] or metrics.get('fallback') is not False):
        raise ValueError('Worker ASR selection mismatch; result rejected, no fallback')


def verify_gpu_runtime():
    for row in json.loads((ROOT / 'gpu-runtime-lock.json').read_text(encoding='utf-8')):
        try:
            actual = importlib.metadata.version(row['name'])
        except importlib.metadata.PackageNotFoundError:
            actual = None
        if actual != row['version']:
            raise ValueError('Missing/wrong GPU runtime: ' + row['name'] + '. Run setup-gpu.cmd explicitly; no fallback.')
    identity = {}
    for row in json.loads((ROOT / 'gpu-dll-lock.json').read_text(encoding='utf-8')):
        path = contained(ROOT, ROOT / row['file'])
        if not path.is_file() or path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
            raise ValueError('Missing/corrupt GPU DLL: ' + row['file'] + '. Run setup-gpu.cmd explicitly; no fallback.')
        identity[row['file']] = row['sha256']
    if not identity:
        raise ValueError('Empty GPU DLL lock')
    return identity


def prepare_gpu_runtime():
    """Verify and load only app-owned NVIDIA DLLs before importing CT2/faster-whisper."""
    global _GPU_IDENTITY
    if _GPU_IDENTITY is not None:
        return _GPU_IDENTITY
    if sys.platform != 'win32' or not hasattr(os, 'add_dll_directory'):
        raise ValueError('GPU profile requires the pinned Windows x64 runtime; no CPU fallback')
    identity = verify_gpu_runtime()
    paths = [contained(ROOT, ROOT / p) for p in identity]
    # add_dll_directory affects dependency resolution, not machine/user PATH or registry.
    for directory in dict.fromkeys(p.parent for p in paths):
        _DLL_DIRECTORIES.append(os.add_dll_directory(str(directory)))
    order = sorted(p.name for p in paths if p.name.startswith('nvrtc'))
    order += ['cublasLt64_12.dll', 'cublas64_12.dll']
    order += sorted(p.name for p in paths if p.name.startswith('cudnn'))
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    kernel.GetModuleFileNameW.restype = ctypes.c_uint
    for name in order:
        path = next(p for p in paths if p.name == name)
        module = ctypes.WinDLL(str(path), winmode=0x00001100)  # DLL_LOAD_DIR | DEFAULT_DIRS
        actual = ctypes.create_unicode_buffer(32768)
        if not kernel.GetModuleFileNameW(module._handle, actual, len(actual)) or Path(actual.value).resolve() != path.resolve():
            raise ValueError('GPU DLL loaded from unexpected location: ' + name)
        _DLL_MODULES.append(module)
    _GPU_IDENTITY = identity
    return identity


def load_asr(threads, profile='small-cpu'):
    """One admitted model per worker. Hash once at load, never once per eight-second chunk."""
    if profile == 'gigaam-v4-gpu':
        from gigaam_adapter import GigaAMResident
        resident = GigaAMResident(threads)
        return resident, resident.metrics
    from local_inference import verify_assets
    config = profile_config(profile)
    started = time.monotonic()
    identity = verify_assets(config['group'])
    dll_identity = None
    if config['device'] == 'cuda':
        dll_identity = prepare_gpu_runtime()
    import onnxruntime
    onnxruntime.disable_telemetry_events()
    import ctranslate2
    from faster_whisper import WhisperModel
    supported = sorted(ctranslate2.get_supported_compute_types(config['device'], 0))
    if config['compute_type'] not in supported:
        raise ValueError(f'ASR {profile}: unsupported compute type; supported={supported}; no fallback')
    load_started = time.monotonic()
    model = None
    try:
        model = WhisperModel(str(ROOT / 'models' / config['group']), device=config['device'], device_index=0,
                             compute_type=config['compute_type'], cpu_threads=threads, num_workers=1,
                             local_files_only=True)
        native = model.model
        actual_device, actual_compute = native.device, native.compute_type
        allowed = {'int8', 'int8_float32'} if profile == 'small-cpu' else {'int8_float16'}
        if actual_device != config['device'] or actual_compute not in allowed:
            raise ValueError(f'Actual ASR backend differs: {actual_device}/{actual_compute}; no fallback')
        if native.device_index != [0]:
            raise ValueError('Unexpected ASR device index; only device 0 is admitted')
        loaded_seconds = time.monotonic() - load_started
        warmup_seconds = None
        if config['device'] == 'cuda':
            # Execute the real convolution/encoder before capture admission (including lazy cuDNN loads).
            import numpy as np
            warmup_started = time.monotonic()
            encoded = model.encode(np.zeros((128, 3000), dtype=np.float32))
            del encoded
            warmup_seconds = round(time.monotonic() - warmup_started, 3)
    except Exception as error:
        if model is not None:
            model.model.unload_model()
        raise RuntimeError(f'ASR {profile} load failed; no fallback. Select --asr-profile small-cpu explicitly if needed. {type(error).__name__}: {error}') from error
    lock_name = 'gpu-model-lock.json' if profile == 'large-v3-gpu' else 'model-lock.json'
    rows = json.loads((ROOT / lock_name).read_text(encoding='utf-8'))
    model_row = next(row for row in rows if row['file'] == f'models/{config["group"]}/model.bin')
    metrics = dict(asr_profile=profile, device=actual_device, compute_type=config['compute_type'],
                   actual_compute_type=actual_compute, device_index=native.device_index,
                   supported_compute_types=supported, runtime='faster-whisper 1.2.1 / CTranslate2 4.6.0',
                   model=identity, model_repo=model_row['repo'], model_revision=model_row['revision'],
                   model_sha256=model_row['sha256'], gpu_dlls=dll_identity, threads=threads,
                   beam_size=config['beam_size'], load_seconds=round(loaded_seconds, 3),
                   warmup_encoder_seconds=warmup_seconds,
                   preflight_load_seconds=round(time.monotonic()-started, 3), fallback=False)
    return model, metrics

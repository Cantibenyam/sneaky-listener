"""Explicit pinned GPU provisioning. No source builds, driver/system changes or inference."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from notes_core import contained
from provision import ROOT, fetch_locked


def main(argv=None):
    parser = argparse.ArgumentParser(description='Explicit full large-v3 and app-local NVIDIA Windows wheels')
    parser.add_argument('--check', action='store_true', help='Verify local models/DLLs only; no network/install/GPU execution')
    args = parser.parse_args(argv)
    python = contained(ROOT, ROOT / '.venv/Scripts/python.exe')
    if (sys.platform != 'win32' or struct.calcsize('P') != 8 or sys.version_info[:2] != (3, 10)
            or Path(sys.executable).resolve() != python.resolve()):
        raise ValueError('Run with app .venv Windows x64 Python 3.10 only; run setup.cmd --small-only first')
    for folder in (ROOT / 'state', ROOT / 'cache/tmp', ROOT / 'cache/pip', ROOT / 'wheelhouse'):
        contained(ROOT, folder).mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = os.environ['TMP'] = str(ROOT / 'cache/tmp')
    lock = contained(ROOT, ROOT / 'state/activity.lock')
    with lock.open('x') as f:
        f.write(json.dumps(dict(pid=os.getpid(), activity='GPU provisioning/check')))
    try:
        if not args.check:
            models = json.loads((ROOT / 'gpu-model-lock.json').read_text(encoding='utf-8'))
            runtime = json.loads((ROOT / 'gpu-runtime-lock.json').read_text(encoding='utf-8'))
            rows = models + [dict(row, file='wheelhouse/' + row['file']) for row in runtime]
            fetch_locked(rows, ledger_name='gpu-downloads.json', budget=8 * 1024**3)
            env = dict(os.environ, PIP_CACHE_DIR=str(ROOT / 'cache/pip'), PIP_DISABLE_PIP_VERSION_CHECK='1')
            # Pinned wheels contain data/DLLs and empty package initializers, no .pth/install hooks.
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install',
                            '--no-index', '--no-deps', '--only-binary=:all:', '--require-hashes',
                            '--find-links', str(ROOT / 'wheelhouse'), '-r', str(ROOT / 'requirements-gpu.lock')],
                           cwd=ROOT, env=env, check=True)
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--disable-pip-version-check', 'check'],
                           cwd=ROOT, env=env, check=True)
        from local_inference import verify_assets
        from asr_profiles import verify_gpu_runtime
        identity = verify_assets('whisper-large-v3')
        dlls = verify_gpu_runtime()
        print(f'Verified {len(identity)} large-v3 assets and {len(dlls)} pinned NVIDIA DLLs. No inference run.')
        return 0
    finally:
        lock.unlink()


if __name__ == '__main__':
    raise SystemExit(main())

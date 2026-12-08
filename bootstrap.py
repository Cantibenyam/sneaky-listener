"""Pinned wheel-only installation into the owned directory; no compiler, global install or model load."""
import json
import os
import struct
import subprocess
import sys
import venv
from pathlib import Path
from provision import ROOT, fetch_locked
from notes_core import contained


def main():
    if sys.platform != 'win32' or struct.calcsize('P') != 8 or sys.version_info[:2] != (3, 10):
        raise SystemExit('Use Windows x64 Python 3.10: py -3.10 bootstrap.py')
    state = contained(ROOT, ROOT / 'state')
    state.mkdir(exist_ok=True)
    lock = state / 'activity.lock'
    try:
        with lock.open('x') as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit('Provisioning already locked. Check previous process before deleting state/activity.lock.')
    try:
        rows = json.loads((ROOT / 'runtime-lock.json').read_text(encoding='utf-8'))
        fetch_locked([dict(row, file='wheelhouse/' + row['file']) for row in rows])
        temporary = contained(ROOT, ROOT / 'cache/tmp')
        temporary.mkdir(parents=True, exist_ok=True)
        os.environ['TMP'] = os.environ['TEMP'] = str(temporary)
        destination = contained(ROOT, ROOT / '.venv')
        if not destination.exists():
            venv.EnvBuilder(with_pip=True).create(destination)
        python = destination / 'Scripts/python.exe'
        env = dict(os.environ, PIP_CACHE_DIR=str(ROOT / 'cache/pip'), PIP_DISABLE_PIP_VERSION_CHECK='1', TMP=str(ROOT / 'cache/tmp'), TEMP=str(ROOT / 'cache/tmp'))
        Path(env['TEMP']).mkdir(parents=True, exist_ok=True)
        subprocess.run([str(python), '-m', 'pip', '--isolated', '--disable-pip-version-check', 'install', '--no-index', '--no-deps', '--require-hashes', '--find-links', str(ROOT / 'wheelhouse'), '-r', str(ROOT / 'requirements.lock')], check=True, cwd=ROOT, env=env)
        subprocess.run([str(python), '-m', 'pip', 'check'], check=True, cwd=ROOT, env=env)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()

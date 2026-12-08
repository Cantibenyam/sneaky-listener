"""Explicit app-only GigaAM provisioning. No inference-time network or original-venv edits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile
from notes_core import contained, sha256_file
ROOT = Path(__file__).resolve().parent
BUDGET = 8 * 1024**3


def locks():
    return [row for name in ('gigaam-runtime-lock.json', 'gigaam-model-lock.json')
            for row in json.loads((ROOT / name).read_text(encoding='utf-8'))]


def check_artifacts():
    for row in locks():
        path = contained(ROOT, ROOT / row['file'])
        if not path.is_file() or path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
            raise ValueError('Missing/corrupt GigaAM asset: ' + row['file'] + '; run setup-gigaam.cmd explicitly; no fallback/download at inference')


def download(rows):
    ledger_path = ROOT / 'state/gigaam-downloads.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {'bytes_received': 0}
    def save():
        tmp = ledger_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(ledger, indent=2), encoding='utf-8')
        tmp.replace(ledger_path)
    for row in rows:
        path = contained(ROOT, ROOT / row['file'])
        if path.exists():
            if path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
                raise ValueError('Existing artifact corrupt; not overwritten: ' + row['file'])
            continue
        if 'locally built' in row.get('origin', ''):
            raise ValueError('Local pure-Python wheel missing; see GIGAAM.md rebuild recipe')
        if urllib.parse.urlsplit(row['url']).hostname not in {'huggingface.co', 'files.pythonhosted.org', 'download-r2.pytorch.org', 'download.pytorch.org'}:
            raise ValueError('Unapproved artifact origin')
        if ledger['bytes_received'] + row['size'] > BUDGET:
            raise ValueError('8 GiB download budget exhausted; no automatic retry')
        if shutil.disk_usage(ROOT).free < row['size'] * 2 + 1024**3:
            raise ValueError('Not enough disk space plus 1 GiB reserve')
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + '.part')
        if part.exists():
            raise ValueError('Partial artifact retained; explicit review required before retry: ' + str(part))
        print('Downloading', row['file'], row['size'], flush=True)
        try:
            with urllib.request.urlopen(row['url'], timeout=120) as response, part.open('xb') as out:
                count = 0
                while True:
                    block = response.read(min(4 * 1024**2, row['size'] + 1 - count))
                    if not block:
                        break
                    count += len(block)
                    ledger['bytes_received'] += len(block)
                    if count > row['size'] or ledger['bytes_received'] > BUDGET:
                        raise ValueError('Artifact size/download budget exceeded')
                    out.write(block)
                    save()
            if count != row['size'] or sha256_file(part) != row['sha256']:
                raise ValueError('Downloaded size/hash mismatch: ' + row['file'])
            part.rename(path)
        finally:
            save()


def inspect_wheels():
    """Retain metadata, native file inventory, license and startup-hook inspection before install."""
    report = []
    license_root = ROOT / 'licenses/gigaam/runtime'
    license_root.mkdir(parents=True, exist_ok=True)
    for row in json.loads((ROOT / 'gigaam-runtime-lock.json').read_text()):
        with zipfile.ZipFile(ROOT / row['file']) as z:
            names = z.namelist()
            hooks = {n: z.read(n).decode('utf-8') for n in names
                     if n.endswith('.pth') or Path(n).name in ('sitecustomize.py', 'usercustomize.py')}
            reviewed_setuptools = {"distutils-precedence.pth": "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = os.environ.get(var, 'local') == 'local'; enabled and __import__('_distutils_hack').add_shim(); \n"}
            if hooks and not (row['name'] == 'setuptools' and row['version'] == '80.9.0' and hooks == reviewed_setuptools):
                raise ValueError('Unexpected Python startup hook: ' + row['file'])
            metadata = next(n for n in names if n.endswith('.dist-info/METADATA'))
            native = [n for n in names if n.endswith(('.dll', '.pyd', '.exe'))]
            licenses = [n for n in names if any(term in n.casefold() for term in ('license', 'licence', 'copying')) and not n.endswith('/')]
            for n in licenses:
                if z.getinfo(n).file_size > 8 * 1024**2:
                    raise ValueError('License file too large')
                p = license_root / row['name'] / n.replace('/', '__')
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(n))
            report.append(dict(file=row['file'], native=native, licenses=licenses,
                               metadata=z.read(metadata).decode('utf-8'), startup_hooks=hooks))
    report_path = ROOT / 'evidence/gigaam-implementation/wheel-inspection.json'
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Explicit pinned GigaAM Windows CUDA venv, separate from Whisper/Qwen')
    parser.add_argument('--check', action='store_true', help='Local artifact/version check only, no GPU execution/network')
    parser.add_argument('--download-only', action='store_true', help='Download+inspect only, no install/native import')
    args = parser.parse_args(argv)
    if sys.platform != 'win32' or struct.calcsize('P') != 8 or sys.version_info[:2] != (3, 10):
        raise ValueError('Requires Windows x64 Python 3.10; no compilation or fallback')
    for f in ('state', 'cache/tmp', 'cache/pip', 'wheelhouse/gigaam'):
        contained(ROOT, ROOT / f).mkdir(parents=True, exist_ok=True)
    lock = contained(ROOT, ROOT / 'state/activity.lock')
    with lock.open('x') as f:
        f.write(json.dumps(dict(pid=os.getpid(), activity='GigaAM provisioning/check')))
    try:
        if not args.check:
            download(locks())
            inspect_wheels()
            if args.download_only:
                return 0
            venv = ROOT / '.venv-gigaam'
            python = venv / 'Scripts/python.exe'
            env = dict(os.environ, TEMP=str(ROOT / 'cache/tmp'), TMP=str(ROOT / 'cache/tmp'),
                       PIP_CACHE_DIR=str(ROOT / 'cache/pip'), PIP_DISABLE_PIP_VERSION_CHECK='1')
            if not python.exists():
                subprocess.run([sys._base_executable, '-m', 'venv', str(venv)], env=env, cwd=ROOT, check=True)
            # --no-deps, no index, binary wheel/hash pins only. No setup/remote code hooks.
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--disable-pip-version-check',
                            '--cache-dir', str(ROOT / 'cache/pip'), 'install',
                            '--no-index', '--no-deps', '--only-binary=:all:', '--require-hashes',
                            '--find-links', str(ROOT / 'wheelhouse/gigaam'), '--find-links', str(ROOT / 'wheelhouse'),
                            '-r', str(ROOT / 'requirements-gigaam.lock')], env=env, cwd=ROOT, check=True)
            subprocess.run([str(python), '-m', 'pip', '--isolated', '--disable-pip-version-check', 'check'], env=env, cwd=ROOT, check=True)
        check_artifacts()
        python = contained(ROOT, ROOT / '.venv-gigaam/Scripts/python.exe')
        if not python.is_file():
            raise ValueError('Missing GigaAM venv; run setup-gigaam.cmd explicitly')
        env = dict(os.environ, TEMP=str(ROOT / 'cache/tmp'), TMP=str(ROOT / 'cache/tmp'), PYTHONIOENCODING='utf-8')
        subprocess.run([str(python), '-c', 'from gigaam_adapter import verify_runtime; print(verify_runtime())'],
                       cwd=ROOT, env=env, check=True)
        print('GigaAM artifacts verified. Original Whisper/Qwen venv and assets unchanged. Native CUDA trial is a separate check.')
        return 0
    finally:
        lock.unlink()


if __name__ == '__main__':
    raise SystemExit(main())

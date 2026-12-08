"""Optional explicit OFFLINE rebuild of the sole reviewed pure-Python sdist.
Requires the pinned GigaAM venv/build tools and archive. No compiler/network.
"""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from notes_core import contained, sha256_file
ROOT = Path(__file__).resolve().parent


def main():
    if Path(sys.prefix).resolve() != (ROOT / '.venv-gigaam').resolve():
        raise ValueError('Use .venv-gigaam Python only')
    for package, version in [('setuptools','80.9.0'),('wheel','0.45.1'),('pip','22.3.1')]:
        if importlib.metadata.version(package) != version:
            raise ValueError('Wrong pinned build tool: ' + package)
    row = json.loads((ROOT / 'gigaam-build-lock.json').read_text(encoding='utf-8'))
    source = contained(ROOT, ROOT / row['file'])
    if not source.is_file() or source.stat().st_size != row['size'] or sha256_file(source) != row['sha256']:
        raise ValueError('Missing/corrupt reviewed official antlr sdist')
    output = next(r for r in json.loads((ROOT / 'gigaam-runtime-lock.json').read_text()) if r['name']=='antlr4-python3-runtime')
    lock = ROOT / 'state/activity.lock'
    with lock.open('x') as f:
        f.write(json.dumps(dict(pid=os.getpid(),activity='explicit pure Python antlr rebuild')))
    try:
        with tempfile.TemporaryDirectory(dir=ROOT / 'cache/tmp', prefix='antlr-rebuild-') as temp:
            temp = Path(temp)
            with tarfile.open(source) as archive:
                total = 0
                for member in archive.getmembers():
                    target = (temp / member.name).resolve()
                    total += member.size
                    if (not target.is_relative_to(temp.resolve()) or member.issym() or member.islnk()
                            or member.size > 2*1024**2 or total > 10*1024**2):
                        raise ValueError('Unsafe/oversized archive')
                    if member.isdir():
                        target.mkdir(parents=True,exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True,exist_ok=True)
                        target.write_bytes(archive.extractfile(member).read())
            wheels = temp / 'wheels'
            env = dict(os.environ,TEMP=str(ROOT/'cache/tmp'),TMP=str(ROOT/'cache/tmp'),
                       PIP_CACHE_DIR=str(ROOT/'cache/pip'),SOURCE_DATE_EPOCH='1704067200')
            subprocess.run([sys.executable,'-m','pip','--isolated','--disable-pip-version-check',
                            '--cache-dir',str(ROOT/'cache/pip'),'wheel',
                            '--no-index','--no-build-isolation','--no-deps','--wheel-dir',str(wheels),
                            str(temp/'antlr4-python3-runtime-4.9.3')],cwd=ROOT,env=env,check=True)
            built = wheels / Path(output['file']).name
            if built.stat().st_size != output['size'] or sha256_file(built) != output['sha256']:
                raise ValueError('Rebuild differs from pinned wheel; nothing replaced')
            final = contained(ROOT,ROOT/output['file'])
            if final.exists():
                if sha256_file(final) != output['sha256']:
                    raise ValueError('Existing wheel differs; not overwritten')
            else:
                with final.open('xb') as f:
                    f.write(built.read_bytes())
            print('Byte-identical pure-Python wheel verified:',output['sha256'])
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()

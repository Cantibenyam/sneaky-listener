"""Explicit network provisioning only. Ordinary inference never imports this module."""
import argparse
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from notes_core import contained, sha256_file

ROOT = Path(__file__).resolve().parent
BUDGET = 12 * 1024**3


def fetch_locked(rows, *, ledger_name='downloads.json', budget=BUDGET):
    state = contained(ROOT, ROOT / 'state')
    state.mkdir(exist_ok=True)
    ledger_path = contained(ROOT, state / ledger_name)
    ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else {'bytes_received': 0}
    def save_ledger():
        temp = contained(ROOT, ledger_path.with_suffix('.tmp'))
        temp.write_text(json.dumps(ledger, indent=2), encoding='utf-8')
        for attempt in range(21):
            try:
                temp.replace(ledger_path)
                break
            except PermissionError:
                if attempt == 20:
                    raise
                time.sleep(0.1)  # Windows scanners may briefly hold the destination open.
    for row in rows:
        path = contained(ROOT, ROOT / row['file'])
        if not (row['file'].startswith('models/') or row['file'].startswith('wheelhouse/')):
            raise ValueError('Недопустимая запись в lock-файле')
        if path.exists():
            if path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
                raise ValueError(f'Повреждён существующий артефакт: {path}. Удалите его явно и повторите provisioning.')
            print('Verified:', row['file'], flush=True)
            continue
        if ledger['bytes_received'] + row['size'] > budget:
            raise ValueError('Лимит загрузок исчерпан; автоматический повтор запрещён')
        if shutil.disk_usage(ROOT).free < row['size'] + 1024**3:
            raise ValueError('Недостаточно дискового пространства (нужен запас 1 GiB)')
        url = row['url']
        if not url.startswith(('https://huggingface.co/', 'https://files.pythonhosted.org/', 'https://github.com/abetlen/llama-cpp-python/releases/')):
            raise ValueError('Неутверждённый источник загрузки')
        path.parent.mkdir(parents=True, exist_ok=True)
        part = contained(ROOT, path.with_name(path.name + '.part'))
        print('Downloading:', row['file'], row['size'], 'bytes', flush=True)
        received = part.stat().st_size if part.exists() else 0
        if received > row['size']:
            raise ValueError('Слишком большой .part; удалите его явно')
        started = time.monotonic()
        try:
            request = urllib.request.Request(url, headers={'Range': f'bytes={received}-'} if received else {})
            with urllib.request.urlopen(request, timeout=90) as response:
                if received and response.status == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {received}-'):
                        raise ValueError('Неверный Content-Range')
                    print('Resuming at', received, flush=True)
                elif received:
                    print('Server ignored Range; restarting owned .part', flush=True)
                    received = 0
                output = part.open('ab' if received else 'wb')
                try:
                    while True:
                        chunk = response.read(min(1024 * 1024, row['size'] + 1 - received))
                        if not chunk:
                            break
                        received += len(chunk)
                        ledger['bytes_received'] += len(chunk)
                        if received > row['size'] or ledger['bytes_received'] > budget:
                            raise ValueError('Размер загрузки превысил утверждённый предел')
                        output.write(chunk)
                        save_ledger()
                finally:
                    output.close()
            if received != row['size'] or sha256_file(part) != row['sha256']:
                raise ValueError(f'Не совпал размер или SHA256: {row["file"]}')
            # No overwrite of an existing final artifact, including a racing process.
            with path.open('xb') as output, part.open('rb') as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
            part.unlink()
            print('OK:', row['file'], f'{time.monotonic() - started:.2f}s', row['sha256'], flush=True)
        finally:
            save_ledger()


def main():
    parser = argparse.ArgumentParser(description='Явно загрузить/проверить закреплённые локальные модели')
    parser.add_argument('--check', action='store_true', help='Только локальная проверка, без сети')
    args = parser.parse_args()
    rows = json.loads((ROOT / 'model-lock.json').read_text(encoding='utf-8'))
    if args.check:
        for row in rows:
            path = contained(ROOT, ROOT / row['file'])
            if not path.is_file() or path.stat().st_size != row['size'] or sha256_file(path) != row['sha256']:
                raise SystemExit('Missing/corrupt: ' + row['file'])
            print('OK:', row['file'])
        return
    lock = contained(ROOT, ROOT / 'state/activity.lock')
    lock.parent.mkdir(exist_ok=True)
    try:
        with lock.open('x') as f:
            f.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit('Provisioning lock exists. Check the previous process before removing state/activity.lock.')
    try:
        fetch_locked(rows)
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()

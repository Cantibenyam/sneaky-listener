"""Dependency-free draft-note contracts and Obsidian publishing; model prose is inert data."""
import hashlib
import html
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

MAX_TEXT_BYTES = 4 * 1024 * 1024
MAX_TEXT_CHARS = 1_000_000
MAX_SEGMENTS = 20_000
MAX_AUDIO_BYTES = 1024 * 1024 * 1024
MAX_AUDIO_SECONDS = 4 * 3600
NOTES_VERSION = 2
MAX_NOTE_PARTS = 512
MAX_PROSE_CHARS = 420
MAX_CITATIONS = 12
RESERVED = {'CON', 'PRN', 'AUX', 'NUL'} | {f'{prefix}{n}' for prefix in ('COM', 'LPT') for n in range(1, 10)}


def safe_name(name):
    if (not isinstance(name, str) or not name or len(name) > 64 or name != name.strip()
            or name.endswith('.') or name in ('.', '..')
            or re.search(r'[\x00-\x1f<>:"/\\|?*\[\]#^]', name)
            or name.split('.')[0].upper() in RESERVED):
        raise ValueError('Недопустимое имя: используйте до 64 букв, цифр, пробелов или дефисов')
    return name


def contained(root, path):
    root, path = Path(root).resolve(), Path(path)
    if not path.resolve().is_relative_to(root):
        raise ValueError('Выход за пределы разрешённой папки')
    # Refuse symlinks/junctions even when they currently point inside the root.
    current = path
    while current != root and current != current.parent:
        if current.is_symlink() or (current.exists() and current.resolve() != current.absolute()):
            raise ValueError('Ссылки/junction в папке вывода запрещены')
        current = current.parent
    return path


def new_run(vault, title):
    safe_name(title)
    vault = Path(vault).absolute()
    vault.mkdir(parents=True, exist_ok=True)
    base = contained(vault, vault / 'Разговоры')
    base.mkdir(exist_ok=True)
    run = contained(vault, base / f'{datetime.now():%Y%m%d-%H%M%S}-{title}-{uuid.uuid4().hex[:10]}')
    run.mkdir(exist_ok=False)
    return run


def write_new(path, text):
    path = Path(path)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)


def sha256_file(path, max_bytes=None):
    h, total = hashlib.sha256(), 0
    with Path(path).open('rb') as f:
        while True:
            count = 1024 * 1024 if max_bytes is None else min(1024 * 1024, max_bytes + 1 - total)
            part = f.read(count)
            if not part:
                break
            total += len(part)
            if max_bytes is not None and total > max_bytes:
                raise ValueError('Файл вырос сверх разрешённого размера во время чтения')
            h.update(part)
    return h.hexdigest()


def split_text(text, limit):
    if limit < 1:
        raise ValueError('Размер фрагмента должен быть положительным')
    pieces = []
    while text:
        end = min(len(text), limit)
        if end < len(text):
            boundary = max(text.rfind('\n', 0, end), text.rfind(' ', 0, end))
            if boundary >= limit // 2:
                end = boundary + 1
        pieces.append(text[:end])
        text = text[end:]
    return pieces


def text_segments(text):
    if not text.strip():
        raise ValueError('Пустой текст: нет материала для заметок')
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError('Текст больше 1 000 000 символов; разделите файл явно')
    pieces = [part for line in text.splitlines(keepends=True) for part in split_text(line, 320)]
    if len(pieces) > MAX_SEGMENTS:
        raise ValueError('Больше 20 000 фрагментов; разделите текст явно')
    return [dict(id=i + 1, text=p, start=None, end=None) for i, p in enumerate(pieces)]


def safe_text(text):
    text = html.escape(str(text), quote=False)
    for char in '\\`*_{}[]()#+-!|~:':
        text = text.replace(char, '\\' + char)
    return text.replace('\r', '').replace('\n', '\n> ')


def stamp(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}' if hours else f'{minutes:02}:{seconds:02}'


def wiki(vault, path, label, block=''):
    relative = Path(path).relative_to(vault).with_suffix('').as_posix()
    return f'[[{relative}{block}|{label}]]'


def validate_note_part(value, allowed, *, normalization=None):
    """Structural/citation validation, NOT a factuality or entailment check."""
    if not isinstance(value, dict) or set(value) != {'summary', 'notes'}:
        raise ValueError('Модель вернула неверную структуру пересказа')
    result, seen = {}, {}
    normalization = normalization if normalization is not None else {}
    def count(key):
        normalization[key] = normalization.get(key, 0) + 1
    for field, minimum, maximum in (('summary', 1, 2), ('notes', 0, 4)):
        items = value[field]
        if not isinstance(items, list) or not minimum <= len(items) <= maximum:
            raise ValueError('Неверное число пунктов пересказа')
        result[field] = []
        for item in items:
            if not isinstance(item, dict) or set(item) != {'text', 'ids'}:
                raise ValueError('Неверная структура пункта пересказа')
            text, ids = item['text'], item['ids']
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Пустой/нестроковый текст пересказа')
            # Check the original length BEFORE whitespace normalization: never hide overflow.
            if len(text) > MAX_PROSE_CHARS:
                raise ValueError('Слишком длинный текст пересказа (максимум 420 символов)')
            if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u2028-\u202e\u2066-\u2069\ud800-\udfff]', text):
                raise ValueError('Недопустимый управляющий символ в пересказе')
            if not re.search('[А-Яа-яЁё]', text):
                raise ValueError('Пересказ не содержит русского текста')
            normalized = re.sub(r'[ \t\r\n]+', ' ', text).strip()
            if normalized != text:
                count('whitespace_items_normalized')
            text = normalized
            if (not isinstance(ids, list) or not 1 <= len(ids) <= MAX_CITATIONS
                    or any(type(i) is not int or i not in allowed for i in ids)):
                raise ValueError('Модель сослалась на отсутствующий фрагмент')
            key = ' '.join(text.casefold().split())
            if key in seen:
                previous = seen[key]
                merged = list(dict.fromkeys(previous['ids'] + ids))
                if len(merged) <= MAX_CITATIONS:
                    previous['ids'] = merged
                    count('duplicate_items_removed')
                    continue
                # Do not lose provenance or enlarge the per-item citation cap to remove a cosmetic repeat.
                count('duplicate_items_retained_citation_limit')
            item = dict(text=text, ids=list(dict.fromkeys(ids)))
            seen.setdefault(key, item)
            result[field].append(item)
    return result


def validate_notes(value, source_ids, *, normalization=None):
    """Verify version, complete ordered source coverage and each part's citation scope."""
    if (not isinstance(value, dict) or set(value) != {'version', 'parts'}
            or type(value['version']) is not int or value['version'] != NOTES_VERSION):
        raise ValueError('Несовместимая версия заметок')
    parts = value['parts']
    if not isinstance(parts, list) or not 1 <= len(parts) <= MAX_NOTE_PARTS:
        raise ValueError('Неверное число частей заметок')
    result, covered = [], []
    for part in parts:
        if not isinstance(part, dict) or set(part) != {'source_ids', 'summary', 'notes'}:
            raise ValueError('Неверная структура части заметок')
        ids = part['source_ids']
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 40
                or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)):
            raise ValueError('Неверные ID источника части')
        checked = validate_note_part({k: part[k] for k in ('summary', 'notes')}, set(ids), normalization=normalization)
        result.append(dict(source_ids=list(ids), **checked))
        covered.extend(ids)
    if covered != list(source_ids) or len(set(covered)) != len(covered):
        raise ValueError('Неполное/повторное покрытие источника; публикация запрещена')
    return dict(version=NOTES_VERSION, parts=result)


def write_transcript(run, vault, segments, source, digest):
    if not segments or len(segments) > MAX_SEGMENTS:
        raise ValueError('Нет речи или слишком много фрагментов')
    text = '# Расшифровка\n\nПолный источник для проверки заметок. ASR может ошибаться; говорящие не определяются.\n\n'
    text += f'Исходный файл: {safe_text(source)}\n\nSHA256: `{digest}`\n\n'
    for s in segments:
        label = stamp(s['start']) if s['start'] is not None else f'Фрагмент {s["id"]}'
        text += f'### {label}\n\n> {safe_text(s["text"])}\n\n^s{s["id"]}\n\n'
    write_new(run / 'Расшифровка.md', text)
    write_new(run / 'Расшифровка.txt', ''.join(s['text'] for s in segments))
    write_new(run / 'segments.json', json.dumps(segments, ensure_ascii=False, indent=2))


def write_notes(run, vault, segments, notes, metrics):
    # Validate the whole result before creating any note. Never publish a valid prefix.
    publication_stats = {}
    notes = validate_notes(notes, [s['id'] for s in segments], normalization=publication_stats)
    normalization = dict(metrics.get('notes', {}).get('prose_normalization', {}))
    for key, count in publication_stats.items():
        # The canonical worker payload may retain a repeat when merging would exceed 12 citations.
        # Revalidation observes that same repeat; do not count it twice.
        normalization[key] = max(normalization.get(key, 0), count)
    metrics['prose_normalization'] = normalization
    lookup = {s['id']: s for s in segments}
    index = '# Заметки по обсуждению\n\n'
    index += ('**Черновик, сгенерированный ИИ.** Это пересказ, а не дословные цитаты. '
              'Ссылки подтверждают существование фрагментов, но НЕ истинность и не точность выводов модели. '
              'Проверьте смысл, сомнения и возражения по источнику. ASR может ошибаться; '
              'пересказ не является доказанным исправлением распознавания. Говорящие не определяются.\n\n')
    if normalization:
        index += ('Примечание о формате ИИ: нормализованы пробелы/переносы в пунктах: '
                  f'{normalization.get("whitespace_items_normalized", 0)}; точные повторы объединены: '
                  f'{normalization.get("duplicate_items_removed", 0)}; оставлены из-за предела ссылок: '
                  f'{normalization.get("duplicate_items_retained_citation_limit", 0)}. '
                  'Смысл не исправлялся и не проверялся автоматически.\n\n')
    index += wiki(vault, run / 'Расшифровка.md', 'Полная расшифровка') + '\n\n'
    multiple = len(notes['parts']) > 1
    if multiple:
        index += ('**Длинный источник: пересказы по частям, НЕ единый общий итог.** '
                  'Все части обработаны по порядку; связи между частями могут быть потеряны, повторы возможны.\n\n')
    selected = set()
    for n, part in enumerate(notes['parts'], 1):
        if multiple:
            index += f'## Часть {n} из {len(notes["parts"])} (фрагменты {part["source_ids"][0]}–{part["source_ids"][-1]})\n\n'
        level = '###' if multiple else '##'
        for field, heading in (('summary', 'Кратко'), ('notes', 'Контекст и важные детали')):
            if not part[field]:
                continue
            index += f'{level} {heading}\n\n'
            for item in part[field]:
                links = []
                for sid in item['ids']:
                    s = lookup[sid]
                    label = f'Фрагмент {sid}' + (f' · {stamp(s["start"])}' if s['start'] is not None else '')
                    links.append(wiki(vault, run / 'Расшифровка.md', label, f'#^s{sid}'))
                    selected.add(sid)
                index += '- ' + safe_text(item['text']) + '\n\n  Источник: ' + ', '.join(links) + '\n\n'
    missing = [s['id'] for s in segments if s['id'] not in selected]
    metrics['selected_segments'] = len(selected)
    metrics['total_segments'] = len(segments)
    metrics['notes_version'] = NOTES_VERSION
    if missing:
        index += '## Не процитированы в пересказе\n\nЭто не означает, что фрагменты неважны или их смысл учтён. Проверьте отдельно:\n\n'
        for sid in missing:
            index += '- ' + wiki(vault, run / 'Расшифровка.md', f'Фрагмент {sid}', f'#^s{sid}') + '\n'
    index += '\nПересказ сокращает источник и может упустить важное даже в процитированных фрагментах. Полный текст сохранён.\n'
    write_new(run / 'Заметки.md', index)
    write_new(run / 'run.json', json.dumps(metrics, ensure_ascii=False, indent=2))

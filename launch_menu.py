"""Dependency-free setup prompts. Returns argv, never starts capture itself."""
from notes_core import safe_name


def number(prompt, default, low, high):
    while True:
        value = input(f'{prompt} [{default}]: ').strip() or str(default)
        try:
            if low <= int(value) <= high:
                return value
        except ValueError:
            pass
        print(f'Введите целое число от {low} до {high}.')


def configure():
    """None means exit/cancel, including EOF or Ctrl+C at any setup prompt."""
    try:
        print('\nЛокальные заметки → Obsidian\n'
              'Без облака. ASR trial по умолчанию: GigaAM-v4 RNN-T / native streaming / CUDA.\n'
              'Заметки Qwen: CPU, без изменений. Whisper large-v3 / GPU и small / CPU сохранены.\n'
              'Качество GigaAM на вашей речи ещё не принято. Enter — [значение].')
        while True:
            print('\n1. Микрофон\n2. Аудиофайл\n3. Текстовый файл\n'
                  '4. Показать входные аудиоустройства (без записи)\n'
                  '5. Звук компьютера (Zoom/Meet, WASAPI loopback)\n'
                  '6. Показать выходные WASAPI устройства (без записи)\n0. Выход')
            choice = input('Режим [1]: ').strip() or '1'
            if choice == '0':
                return None
            if choice == '4':
                from mic_mode import input_devices
                try:
                    input_devices()
                except Exception as error:
                    print(f'Не удалось получить список устройств: {error}')
                continue
            if choice == '6':
                try:
                    from system_audio import output_devices
                    output_devices()
                except Exception as error:
                    print(f'Не удалось получить список outputs: {error}')
                continue
            if choice in ('1', '2', '3', '5'):
                break
            print('Выберите 0, 1, 2, 3, 4, 5 или 6.')
        mode = {'1': 'mic', '2': 'audio', '3': 'text', '5': 'system'}[choice]
        while True:
            title = input('Название новой папки [Обсуждение]: ').strip() or 'Обсуждение'
            try:
                safe_name(title)
                if len(title) > 32:
                    raise ValueError('Название должно быть не длиннее 32 символов.')
                break
            except ValueError as error:
                print(error)
        argv = [mode]
        if mode not in ('mic', 'system'):
            while True:
                source = input('Путь к файлу (можно в кавычках): ').strip()
                if len(source) >= 2 and source[0] == source[-1] and source[0] in ('"', "'"):
                    source = source[1:-1]
                if source and not source.startswith('-'):
                    break
                print('Укажите путь к файлу, не параметр командной строки.')
            argv.append(source)
        selected = 'Qwen / CPU (без ASR)'
        if mode != 'text':
            print('ASR: 1. full Whisper large-v3 / CUDA / int8_float16\n'
                  '     2. прежний small / CPU / int8 (явный fallback)\n'
                  '     3. GigaAM-v4 RNN-T / CUDA / native streaming (trial, по умолчанию).\n'
                  'При ошибке GPU переключения на CPU НЕ будет; запись не включится до preflight.')
            profile = number('Профиль ASR', 3, 1, 3)
            asr_profile, device, selected = {
                '1': ('large-v3-gpu', 'cuda', 'large-v3 / CUDA / int8_float16'),
                '2': ('small-cpu', 'cpu', 'small / CPU / int8'),
                '3': ('gigaam-v4-gpu', 'cuda', 'GigaAM-v4 / CUDA / native streaming trial'),
            }[profile]
            argv += ['--asr-profile', asr_profile, '--device', device]
        else:
            argv += ['--device', 'cpu']
        argv += ['--title', title]
        if mode == 'mic':
            print('Только микрофон: звук Zoom/системы не захватывается.\n'
                  'ASR может отставать; начните с короткой пробы на 10–15 секунд.')
            while True:
                index = input('Индекс микрофона [Enter = системный по умолчанию; список — пункт 4]: ').strip()
                if not index:
                    break
                try:
                    if int(index) >= 0:
                        argv += ['--mic-index', index]
                        break
                except ValueError:
                    pass
                print('Введите неотрицательный индекс или нажмите Enter.')
        if mode == 'system':
            from system_audio import WARNING
            print(WARNING)
            print('ASR может отставать: аудио накапливается в ограниченном WAV, текст задержан. '
                  'После стопа дождитесь обработки; бюджет drain+notes задаётся ниже.')
            while True:
                index = input('Индекс output [Enter = default WASAPI output; список — пункт 6]: ').strip()
                if not index:
                    break
                try:
                    if int(index) >= 0:
                        argv += ['--output-index', index]
                        break
                except ValueError:
                    pass
                print('Введите неотрицательный индекс или нажмите Enter.')
        if mode in ('mic', 'system'):
            maximum = number('Максимальная длительность записи, секунд', 3600, 1, 14400)
            argv += ['--max-seconds', maximum]
        threads = number('Потоки CPU', 4, 1, 16)
        deadline = number('Бюджет обработки, секунд (не длительность записи)', 1800, 1, 86400)
        argv += ['--threads', threads, '--deadline', deadline]
        print(f'\nРежим: {mode}; название: {title}; ASR/модель: {selected}; потоки CPU: {threads}; бюджет: {deadline} s.')
        if mode in ('mic', 'system'):
            source_label = 'WASAPI output (весь звук)' if mode == 'system' else 'Микрофон'
            print(f'{source_label}: {index or "по умолчанию"}; максимум записи: {maximum} s.\n'
                  'Ctrl+C один раз — стоп и создание заметок. Дождитесь «Готово».\n'
                  'Повторный Ctrl+C — отмена. Закрытие окна не гарантирует создание заметок.')
        else:
            print(f'Файл: {source}')
        print('Результат: новая папка в local_meeting_notes\\Vault\\Разговоры.')
        while True:
            confirmation = input('Начать? [y/да/N]: ').strip().casefold()
            if confirmation in ('y', 'yes', 'д', 'да'):
                if mode == 'system':
                    argv.append('--consent-system-audio')
                return argv
            if confirmation in ('', 'n', 'no', 'н', 'нет'):
                print('Запуск отменён. Запись и обработка не начинались.')
                return None
            print('Введите y/да для запуска или n/нет для отмены.')
    except (EOFError, KeyboardInterrupt):
        print('\nНастройка отменена. Запись и обработка не начинались.')
        return None

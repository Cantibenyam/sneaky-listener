"""Windows WASAPI render-loopback adapter. No microphone or playback fallback."""
from importlib.metadata import version
from mic_mode import CAPTURE_BLOCK_SECONDS, run_mic

VERSION = '0.2.12.9'
WARNING = ('ВНИМАНИЕ: записывается ВЕСЬ звук выбранных динамиков/наушников: Zoom/Meet, '
           'уведомления, музыка и другие приложения; это НЕ изоляция одного приложения. '
           'Собственный микрофон не открывается (но его мониторинг/эхо в output тоже попадёт в запись). '
           'Получите согласие участников. WAV и текст останутся локально до явного удаления.')


def runtime():
    try:
        if version('PyAudioWPatch') != VERSION:
            raise ValueError('Нужен закреплённый PyAudioWPatch ' + VERSION + '; повторите setup.cmd')
        import pyaudiowpatch as pa
        return pa
    except (ImportError, OSError) as error:
        raise ValueError('WASAPI runtime недоступен; повторите setup.cmd. Микрофон не используется.') from error


def outputs(context, pa):
    try:
        host = context.get_host_api_info_by_type(pa.paWASAPI)
    except OSError as error:
        raise ValueError('WASAPI недоступен; переключения на микрофон нет') from error
    devices = list(context.get_device_info_generator())
    render = [d for d in devices if d['hostApi'] == host['index']
              and d['maxOutputChannels'] > 0 and not d['isLoopbackDevice']]
    if not render:
        raise ValueError('Выходные WASAPI устройства не найдены')
    return host, devices, render


def resolve(context, pa, index):
    host, devices, render = outputs(context, pa)
    selected = host['defaultOutputDevice'] if index is None else index
    matches = [d for d in render if d['index'] == selected]
    if len(matches) != 1:
        raise ValueError('Неверный output-index/default WASAPI output: нужен render endpoint из --list-outputs, не микрофон/loopback')
    endpoint = matches[0]
    # The pinned library's helper uses substring matching and silently takes the first match.
    # Require its exact documented suffix and a unique name instead; ambiguous devices fail closed.
    loops = [d for d in devices if d['hostApi'] == host['index'] and d['isLoopbackDevice']
             and d['name'] == endpoint['name'] + ' [Loopback]']
    if len(loops) != 1 or sum(d['name'] == endpoint['name'] for d in render) != 1:
        raise ValueError('Нет однозначного WASAPI loopback для выбранного output; никакой другой источник не открыт')
    loop = loops[0]
    rate, channels = loop['defaultSampleRate'], loop['maxInputChannels']
    if (type(channels) is not int or not 1 <= channels <= 8
            or type(rate) not in (int, float) or not 8000 <= rate <= 192000 or int(rate) != rate):
        raise ValueError('Output loopback: поддерживаются 1–8 каналов и 8000–192000 Hz')
    if not context.is_format_supported(int(rate), input_device=loop['index'], input_channels=channels, input_format=pa.paInt16):
        raise ValueError('Выбранный output не поддерживает native-rate PCM16 loopback')
    return dict(backend='WASAPI loopback / PyAudioWPatch ' + VERSION, output_index=endpoint['index'],
                output_name=endpoint['name'], loopback_index=loop['index'], loopback_name=loop['name'],
                native_rate=int(rate), native_channels=channels, stored_channels=1, stored_format='PCM16',
                downmix='equal-weight arithmetic mean of all channels, nearest integer; no gain',
                scope='all audio on selected render endpoint; no application isolation; no microphone stream')


def output_devices():
    pa = runtime()
    context = pa.PyAudio()
    try:
        host, _, render = outputs(context, pa)
        print('WASAPI output endpoints (только список, без открытия streams). Индексы не от sounddevice:')
        for device in render:
            print(f'{device["index"]}: {device["name"]} | {device["defaultSampleRate"]:g} Hz'
                  + (' [default WASAPI output]' if device['index'] == host['defaultOutputDevice'] else ''))
        return 0
    finally:
        context.terminate()


def mono_pcm16(data, frames, channels, rate):
    """Validate native block dimensions before allocating conversion arrays (native bytes already exist)."""
    if (type(frames) is not int or type(channels) is not int or type(rate) is not int
            or not 8000 <= rate <= 192000 or not 1 <= channels <= 8
            or not 0 < frames <= int(rate * CAPTURE_BLOCK_SECONDS)
            or not isinstance(data, bytes) or len(data) != frames * channels * 2):
        raise ValueError('Неверный/слишком большой WASAPI PCM16 block')
    if channels == 1:
        return data
    import numpy as np
    samples = np.frombuffer(data, dtype='<i2').reshape(frames, channels)
    # Eight channels of PCM16 fit int32, avoiding int16 overflow/clipping.
    sums = samples.sum(axis=1, dtype=np.int32)
    return np.rint(sums / channels).astype('<i2').tobytes()


class SystemAudio:
    """Preflight owns only a temporary query context; start is the sole stream activation."""
    def __init__(self, index=None):
        self.pa = runtime()
        self.context, self.stream = None, None
        context = self.pa.PyAudio()
        try:
            self.identity = resolve(context, self.pa, index)
        finally:
            context.terminate()
        self.index = self.identity['output_index']
        self.name = self.identity['output_name']
        self.rate = self.identity['native_rate']
        self.channels = self.identity['native_channels']
        # Import conversion code before starting the native callback, not on its first audio block.
        import numpy
        self.error = None

    def start(self, receive):
        try:
            self.context = self.pa.PyAudio()
            if resolve(self.context, self.pa, self.index) != self.identity:
                raise ValueError('Output изменился после preflight; запуск отменён, повторите выбор устройства')
            def callback(data, frames, timing, status):
                try:
                    pcm = mono_pcm16(data, frames, self.channels, self.rate)
                    keep = receive(pcm, f'WASAPI status={status}' if status else None)
                    return None, self.pa.paContinue if keep else self.pa.paComplete
                except Exception as error:
                    self.error = f'{type(error).__name__}: {error}'[:500]
                    receive(b'', self.error)  # controller records explicit partial, never silence-as-success
                    return None, self.pa.paAbort
            self.stream = self.context.open(format=self.pa.paInt16, channels=self.channels, rate=self.rate,
                                            input=True, output=False, input_device_index=self.identity['loopback_index'],
                                            frames_per_buffer=int(self.rate * CAPTURE_BLOCK_SECONDS),
                                            stream_callback=callback, start=False)
            self.stream.start_stream()
        except BaseException:
            self.stop()
            raise

    @property
    def active(self):
        return self.stream is not None and self.stream.is_active() and self.error is None

    def stop(self):
        try:
            if self.stream is not None:
                try:
                    self.stream.stop_stream()
                finally:
                    self.stream.close()
                    self.stream = None
        finally:
            if self.context is not None:
                self.context.terminate()
                self.context = None


def run_system(args, *, capture_factory=SystemAudio, **kwargs):
    print(WARNING, flush=True)
    if not args.consent_system_audio:
        raise ValueError('Для явного согласия на запись всего output добавьте --consent-system-audio; запись НЕ началась')
    return run_mic(args, capture_factory=capture_factory, source_mode='system', **kwargs)

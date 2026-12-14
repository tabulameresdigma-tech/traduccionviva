import math
import struct
import sys
import time
import types

from traduccionviva.audio import (
    PIPEWIRE_DEFAULT_SINK_TOKEN,
    AudioChunk,
    MicrophoneCapture,
    SpeechSegmenter,
    _parse_sounddevice_id,
    build_pipewire_record_cmd,
    compute_rms,
    normalize_audio_gain,
    pcm16_to_float32,
    sensitivity_to_threshold,
)
from traduccionviva.config import AppConfig


def _make_frame(amplitude: float, samples: int = 1600, freq_hz: float = 440.0) -> bytes:
    """Genera un frame PCM16 mono de 100 ms a 16 kHz."""
    vals = [
        int(max(-1.0, min(1.0, amplitude * math.sin(2.0 * math.pi * freq_hz * i / 16_000))) * 32767)
        for i in range(samples)
    ]
    return struct.pack(f"<{samples}h", *vals)


def test_rms_silence_and_signal() -> None:
    silent = _make_frame(0.0)
    loud = _make_frame(0.5)
    assert compute_rms(silent) == 0.0
    assert 0.30 < compute_rms(loud) < 0.40
    assert pcm16_to_float32(loud).shape == (1600,)


def test_segmenter_ignores_short_click() -> None:
    cfg = AppConfig(min_speech_sec=0.6, silence_to_flush_sec=0.5)
    seg = SpeechSegmenter(cfg)

    emitted = []
    # Solo 0.2 s de ruido seguido de 0.6 s de silencio -> debe descartarse.
    for _ in range(2):
        emitted.extend(seg.push_frame(_make_frame(0.25)))
    for _ in range(6):
        emitted.extend(seg.push_frame(_make_frame(0.0)))

    assert emitted == []


def test_segmenter_emits_after_natural_pause_with_prebuffer() -> None:
    cfg = AppConfig(pre_speech_ms=200, min_speech_sec=0.5, silence_to_flush_sec=0.4)
    seg = SpeechSegmenter(cfg)

    emitted = []
    # 0.3 s de silencio inicial (pre-buffer captura 0.2 s)
    for _ in range(3):
        emitted.extend(seg.push_frame(_make_frame(0.0)))
    # 1.0 s de voz
    for _ in range(10):
        emitted.extend(seg.push_frame(_make_frame(0.25)))
    assert emitted == []
    # 0.4 s de pausa natural -> dispara el bloque
    for _ in range(4):
        emitted.extend(seg.push_frame(_make_frame(0.0)))

    assert len(emitted) == 1
    # 0.2s pre + 1.0s voz + 0.4s silencio = 1.6s
    assert 1.5 <= emitted[0].duration_sec <= 1.7


def test_segmenter_splits_continuous_speech_at_hard_limit() -> None:
    cfg = AppConfig(
        pre_speech_ms=100,
        min_speech_sec=0.5,
        soft_max_chunk_sec=2.0,
        hard_max_chunk_sec=3.0,
    )
    seg = SpeechSegmenter(cfg)

    emitted = []
    # Habla continua sin pausas durante 3.2 s con un breve bajón en el frame 25
    for i in range(32):
        amp = 0.08 if i == 25 else 0.30
        emitted.extend(seg.push_frame(_make_frame(amp)))

    assert len(emitted) >= 1
    assert emitted[0].duration_sec >= 2.0


def test_segmenter_flush_returns_pending_speech() -> None:
    cfg = AppConfig(min_speech_sec=0.4)
    seg = SpeechSegmenter(cfg)

    for _ in range(6):
        seg.push_frame(_make_frame(0.25))

    tail = seg.flush()
    assert tail is not None
    assert tail.duration_sec >= 0.6
    assert seg.flush() is None


def test_segmenter_captures_quiet_distant_voice() -> None:
    cfg = AppConfig()  # Default sensitivity=7 (min_rms_threshold=0.003)
    seg = SpeechSegmenter(cfg)

    emitted = []
    # Piso de ruido real (~0.0003) seguido de voz baja (~0.008 RMS, pico ~0.011)
    for _ in range(5):
        emitted.extend(seg.push_frame(_make_frame(0.0004)))
    for _ in range(10):
        emitted.extend(seg.push_frame(_make_frame(0.011)))
    for _ in range(7):
        emitted.extend(seg.push_frame(_make_frame(0.0004)))

    assert len(emitted) == 1
    assert emitted[0].duration_sec >= 1.0


def test_normalize_audio_gain_and_sensitivity_scale() -> None:
    quiet = pcm16_to_float32(_make_frame(0.04))
    boosted = normalize_audio_gain(quiet)
    assert float(boosted.max()) > 0.55

    silence = pcm16_to_float32(_make_frame(0.0005))
    unchanged = normalize_audio_gain(silence)
    assert float(unchanged.max()) < 0.001

    assert sensitivity_to_threshold(1) > sensitivity_to_threshold(7) > sensitivity_to_threshold(10)
    assert _parse_sounddevice_id(None) is None
    assert _parse_sounddevice_id("sd:3") == 3
    assert _parse_sounddevice_id("7") == 7
    assert _parse_sounddevice_id("alsa_input.foo") is None


def test_sounddevice_callback_emits_single_chunk_and_stops_cleanly(monkeypatch) -> None:
    cfg = AppConfig(pre_speech_ms=200, min_speech_sec=0.4, silence_to_flush_sec=0.4)
    # 0.2s silencio + 0.6s voz + 0.5s silencio -> debe emitir exactamente 1 chunk
    stream_bytes = (
        _make_frame(0.0) * 2
        + _make_frame(0.25) * 6
        + _make_frame(0.0) * 5
    )

    class _FakeRawInputStream:
        def __init__(self, *, callback, blocksize, **kwargs) -> None:
            assert blocksize == 0
            self._callback = callback

        def __enter__(self):
            # Entrega trozos de tamaño irregular (como el buffer nativo de Windows)
            step = 1024
            for i in range(0, len(stream_bytes), step):
                self._callback(stream_bytes[i : i + step], step // 2, None, None)
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    fake_sd = types.SimpleNamespace(RawInputStream=_FakeRawInputStream)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    monkeypatch.setattr("traduccionviva.audio._use_pipewire", lambda: False)

    emitted: list[AudioChunk] = []
    errors: list[str] = []
    mic = MicrophoneCapture(config=cfg, on_chunk=emitted.append, on_error=errors.append)
    mic.start()

    deadline = time.monotonic() + 2.0
    while not emitted and time.monotonic() < deadline:
        time.sleep(0.01)

    mic.stop()
    assert errors == []
    assert len(emitted) == 1
    assert 1.0 <= emitted[0].duration_sec <= 1.3


def test_build_pipewire_record_cmd_supports_system_loopback_and_mics() -> None:
    cmd_default_sink = build_pipewire_record_cmd(
        AppConfig(input_device=PIPEWIRE_DEFAULT_SINK_TOKEN)
    )
    assert "-P" in cmd_default_sink
    assert "{ stream.capture.sink=true }" in cmd_default_sink
    assert "--target" not in cmd_default_sink

    cmd_named_sink = build_pipewire_record_cmd(
        AppConfig(input_device="pw-sink:alsa_output.pci-0000.analog-stereo")
    )
    assert "{ stream.capture.sink=true }" in cmd_named_sink
    assert "--target" in cmd_named_sink
    assert "alsa_output.pci-0000.analog-stereo" in cmd_named_sink

    cmd_mic = build_pipewire_record_cmd(AppConfig(input_device="alsa_input.usb-mic"))
    assert "-P" not in cmd_mic
    assert "--target" in cmd_mic
    assert "alsa_input.usb-mic" in cmd_mic

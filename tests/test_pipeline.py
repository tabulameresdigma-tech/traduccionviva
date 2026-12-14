import threading
import time

from traduccionviva.audio import AudioChunk
from traduccionviva.config import AppConfig
from traduccionviva.pipeline import (
    LiveTranslationEngine,
    LocalSpeechTranslator,
    TranslatedSegment,
    clean_whisper_text,
    split_sentences,
)


def test_clean_whisper_text_filters_hallucinations() -> None:
    assert clean_whisper_text("Thanks for watching.") == ""
    assert clean_whisper_text("  Thank you.  ") == ""
    assert clean_whisper_text("[Music]") == ""
    assert clean_whisper_text("(Applause)") == ""
    assert clean_whisper_text("   ...   ") == ""


def test_clean_whisper_text_keeps_real_speech() -> None:
    text = clean_whisper_text("  Welcome   everyone to   today's architecture talk. ")
    assert text == "Welcome everyone to today's architecture talk."


def test_split_sentences_handles_multiple_sentences() -> None:
    parts = split_sentences("First point. Second point! Any questions?")
    assert parts == ["First point.", "Second point!", "Any questions?"]


class _SlowFakeTranslator:
    def __init__(self, release_load: threading.Event) -> None:
        self._release = release_load
        self._lock = threading.Lock()
        self.is_loaded = False

    def load(self, on_status=None) -> None:
        with self._lock:
            if self.is_loaded:
                return
            self._release.wait(timeout=3.0)
            self.is_loaded = True

    def process_chunk(self, chunk: AudioChunk) -> TranslatedSegment | None:
        return TranslatedSegment(
            original_en="Hello world.",
            translated_es="Hola mundo.",
            timestamp="12:00:00",
        )


def test_engine_start_pause_start_never_spawns_duplicate_mics(monkeypatch) -> None:
    created_mics: list[object] = []
    release_load = threading.Event()

    class _FakeMic:
        def __init__(self, config, on_chunk, on_level=None, on_error=None) -> None:
            self.on_chunk = on_chunk
            self.started = False
            self.stopped = False
            created_mics.append(self)

        def start(self) -> None:
            self.started = True

        def stop(self) -> None:
            self.stopped = True

    monkeypatch.setattr("traduccionviva.pipeline.MicrophoneCapture", _FakeMic)

    emitted: list[TranslatedSegment] = []
    engine = LiveTranslationEngine(
        config=AppConfig(),
        on_segment=emitted.append,
        translator=_SlowFakeTranslator(release_load),
    )

    # Simula doble clic / reinicio mientras los modelos aún están descargando o cargando.
    engine.start()
    engine.pause()
    engine.start()
    release_load.set()

    deadline = time.monotonic() + 3.0
    while not engine.is_running and time.monotonic() < deadline:
        time.sleep(0.01)

    # Da un margen breve por si el primer loader intentara crear un segundo micrófono.
    time.sleep(0.08)
    assert len(created_mics) == 1
    assert engine.is_running

    engine.shutdown()


def test_engine_deduplicates_immediate_identical_segments() -> None:
    emitted: list[TranslatedSegment] = []

    class _StaticTranslator:
        is_loaded = True

        def load(self, on_status=None) -> None:
            pass

        def process_chunk(self, chunk: AudioChunk) -> TranslatedSegment:
            return TranslatedSegment(
                original_en="Welcome everyone.",
                translated_es="Bienvenidos todos.",
                timestamp="12:00:01",
            )

    engine = LiveTranslationEngine(
        config=AppConfig(),
        on_segment=emitted.append,
        translator=_StaticTranslator(),
    )

    seg1 = TranslatedSegment("Welcome everyone.", "Bienvenidos todos.")
    seg2 = TranslatedSegment("Welcome everyone!", "Bienvenidos todos.")
    assert not engine._is_recent_duplicate(seg1, created_at=100.0)
    # Misma traducción llegando < 2.5s después (duplicado de captura/buffer) -> filtrada.
    assert engine._is_recent_duplicate(seg2, created_at=100.4)
    # Si el hablante repite la frase varios segundos después -> sí se permite.
    assert not engine._is_recent_duplicate(seg1, created_at=105.0)


def test_local_translator_uses_beam_context_hotwords_and_phonetic_correction() -> None:
    import types

    calls: list[dict[str, object]] = []

    class _FakeWhisper:
        def transcribe(self, audio, **kwargs):
            calls.append(kwargs)
            seg = types.SimpleNamespace(
                text="Please verify the vebhook cash.",
                words=[
                    types.SimpleNamespace(word=" Please", probability=0.95),
                    types.SimpleNamespace(word=" verify", probability=0.90),
                    types.SimpleNamespace(word=" the", probability=0.99),
                    types.SimpleNamespace(word=" vebhook", probability=0.45),
                    types.SimpleNamespace(word=" cash.", probability=0.50),
                ],
            )
            return [seg], None

    cfg = AppConfig(
        whisper_beam_size=4,
        glossary_text="webhook, cache, Kubernetes",
        phonetic_correction_enabled=True,
        use_rolling_context=True,
    )
    translator = LocalSpeechTranslator(cfg)
    translator._whisper = _FakeWhisper()

    # 0.5 s de PCM16 no silencioso
    pcm = (b"\x00\x10" * 4000)
    chunk = AudioChunk(pcm_bytes=pcm, sample_rate=16_000)

    text1, notes1 = translator.transcribe_english_with_details(chunk)
    assert text1 == "Please verify the webhook cache."
    assert len(notes1) == 2
    assert calls[0]["beam_size"] == 4
    assert calls[0]["word_timestamps"] is True
    assert "webhook" in str(calls[0]["hotwords"])
    assert "webhook" in str(calls[0]["initial_prompt"])

    # La segunda transcripción debe recibir la frase previa en el initial_prompt rodante
    translator.transcribe_english_with_details(chunk)
    assert "Please verify the webhook cache." in str(calls[1]["initial_prompt"])

    translator.reset_context()
    translator.transcribe_english_with_details(chunk)
    assert "Please verify the webhook cache." not in str(calls[2]["initial_prompt"])

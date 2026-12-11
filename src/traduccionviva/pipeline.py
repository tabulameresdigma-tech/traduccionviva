"""Pipeline local: transcripción en inglés (faster-whisper) y traducción al español (NLLB-200)."""

from __future__ import annotations

import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from traduccionviva.audio import (
    AudioChunk,
    MicrophoneCapture,
    normalize_audio_gain,
    pcm16_to_float32,
    sensitivity_to_threshold,
)
from traduccionviva.config import AppConfig

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_BRACKET_NOISE_RE = re.compile(r"^[\[\(][^\]\)]{1,40}[\]\)]$")

_ENGLISH_HALLUCINATIONS = {
    "thank you",
    "thank you.",
    "thank you very much",
    "thank you very much.",
    "thanks for watching",
    "thanks for watching.",
    "thanks for watching!",
    "thanks for listening",
    "thanks for listening.",
    "you",
    "you.",
    "bye",
    "bye.",
    "bye-bye",
    "subscribe",
    "please subscribe",
    "subtitles by the amara.org community",
    "music",
    "applause",
    "laughter",
    "silence",
    "uh",
    "um",
    "hmm",
    "oh",
}


@dataclass(slots=True)
class TranslatedSegment:
    """Resultado de transcribir y traducir un bloque de audio."""

    original_en: str
    translated_es: str
    timestamp: str = ""
    latency_ms: int = 0


def clean_whisper_text(text: str) -> str:
    """Limpia espacios y filtra alucinaciones típicas de Whisper sobre ruido o silencio."""
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return ""
    if _BRACKET_NOISE_RE.match(cleaned):
        return ""
    normalized = cleaned.lower().strip(" .!?,;:-…\"'")
    if not normalized:
        return ""
    if cleaned.lower() in _ENGLISH_HALLUCINATIONS or normalized in _ENGLISH_HALLUCINATIONS:
        return ""
    return cleaned


def split_sentences(text: str) -> list[str]:
    """Divide un bloque en oraciones cortas para evitar truncamiento al traducir."""
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


class LocalSpeechTranslator:
    """Ejecuta faster-whisper (EN) y NLLB-200 CTranslate2 (EN -> ES) 100% en local."""

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config
        self._whisper = None
        self._translator = None
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return (
            self._whisper is not None
            and self._translator is not None
            and self._tokenizer is not None
        )

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._lock:
            if self.is_loaded:
                return

            if on_status:
                on_status(
                    f"Cargando modelo de voz local ({self._cfg.whisper_model}; "
                    "la primera vez descarga ~250 MB)..."
                )
            from faster_whisper import WhisperModel

            self._whisper = WhisperModel(
                self._cfg.whisper_model,
                device="cpu",
                compute_type="int8",
                cpu_threads=self._cfg.cpu_threads,
            )

            if on_status:
                on_status(
                    "Cargando traductor local EN → ES (la primera vez descarga ~600 MB)..."
                )
            import ctranslate2
            from huggingface_hub import snapshot_download
            from tokenizers import Tokenizer

            model_dir = Path(snapshot_download(self._cfg.translator_model))
            self._translator = ctranslate2.Translator(
                str(model_dir),
                device="cpu",
                compute_type="int8",
                inter_threads=2,
                intra_threads=self._cfg.cpu_threads,
            )
            self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def transcribe_english(self, chunk: AudioChunk) -> str:
        if self._whisper is None:
            raise RuntimeError("El modelo Whisper no está cargado.")
        audio = pcm16_to_float32(chunk.pcm_bytes)
        if audio.size < int(self._cfg.sample_rate * 0.25):
            return ""
        audio = normalize_audio_gain(audio)

        segments, _info = self._whisper.transcribe(
            audio,
            language=self._cfg.source_language,
            beam_size=1,
            best_of=1,
            vad_filter=True,
            vad_parameters={
                "threshold": 0.30,
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 250,
            },
            condition_on_previous_text=False,
        )
        raw_text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        return clean_whisper_text(raw_text)

    def translate_en_to_es(self, text_en: str) -> str:
        if self._translator is None or self._tokenizer is None:
            raise RuntimeError("El traductor local no está cargado.")
        sentences = split_sentences(text_en)
        if not sentences:
            return ""

        src_batch = []
        target_prefixes = []
        for sentence in sentences:
            enc = self._tokenizer.encode(sentence, add_special_tokens=False)
            src_batch.append([self._cfg.nllb_source_lang] + enc.tokens + ["</s>"])
            target_prefixes.append([self._cfg.nllb_target_lang])

        results = self._translator.translate_batch(
            src_batch,
            target_prefix=target_prefixes,
            beam_size=2,
            max_decoding_length=256,
        )

        translated_parts: list[str] = []
        for res in results:
            tokens = res.hypotheses[0] if res.hypotheses else []
            if tokens and tokens[0] == self._cfg.nllb_target_lang:
                tokens = tokens[1:]
            token_ids = [
                tid
                for token in tokens
                if (tid := self._tokenizer.token_to_id(token)) is not None
            ]
            piece = self._tokenizer.decode(token_ids, skip_special_tokens=True).strip()
            if piece:
                translated_parts.append(piece)

        return " ".join(translated_parts).strip()

    def process_chunk(self, chunk: AudioChunk) -> TranslatedSegment | None:
        t0 = time.perf_counter()
        text_en = self.transcribe_english(chunk)
        if not text_en:
            return None
        text_es = self.translate_en_to_es(text_en)
        if not text_es:
            return None
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return TranslatedSegment(
            original_en=text_en,
            translated_es=text_es,
            timestamp=time.strftime("%H:%M:%S"),
            latency_ms=elapsed_ms,
        )


class LiveTranslationEngine:
    """Orquesta captura de micrófono, cola de audio e inferencia local sin bloquear la UI."""

    def __init__(
        self,
        config: AppConfig,
        on_segment: Callable[[TranslatedSegment], None],
        on_status: Callable[[str], None] | None = None,
        on_level: Callable[[float, bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_running_changed: Callable[[bool], None] | None = None,
        translator: LocalSpeechTranslator | None = None,
    ) -> None:
        self._cfg = config
        self._on_segment = on_segment
        self._on_status = on_status
        self._on_level = on_level
        self._on_error = on_error
        self._on_running_changed = on_running_changed

        self._translator = translator or LocalSpeechTranslator(config)
        self._queue: queue.Queue[AudioChunk | None] = queue.Queue(maxsize=12)
        self._mic: MicrophoneCapture | None = None
        self._worker: threading.Thread | None = None
        self._starting = False
        self._running = False
        self._shutdown_requested = False
        self._session_id = 0
        self._active_mic_id = 0
        self._last_emitted: tuple[str, str, float] | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_starting(self) -> bool:
        return self._starting

    def set_input_device(self, node_name: str | None) -> None:
        was_active = self._running or self._starting
        if was_active:
            self.pause()
        self._cfg.input_device = node_name
        if was_active:
            self.start()

    def set_sensitivity(self, sensitivity: int) -> None:
        self._cfg.sensitivity = max(1, min(10, int(sensitivity)))
        self._cfg.min_rms_threshold = sensitivity_to_threshold(self._cfg.sensitivity)

    def start(self) -> None:
        with self._lock:
            if self._running or self._starting:
                return
            self._session_id += 1
            session_id = self._session_id
            self._shutdown_requested = False
            self._starting = True

        threading.Thread(
            target=self._start_async,
            args=(session_id,),
            name="traduccionviva-loader",
            daemon=True,
        ).start()

    def _start_async(self, session_id: int) -> None:
        try:
            if not self._translator.is_loaded:
                self._translator.load(on_status=self._emit_status)

            old_mic: MicrophoneCapture | None = None
            with self._lock:
                # Si se pausó o se inició otra sesión mientras cargaban los modelos,
                # aborta sin abrir un segundo micrófono en paralelo.
                if session_id != self._session_id or self._shutdown_requested:
                    return
                old_mic = self._mic
                self._mic = None

            if old_mic is not None:
                old_mic.stop()

            with self._lock:
                if session_id != self._session_id or self._shutdown_requested:
                    return
                self._ensure_worker_locked()
                self._active_mic_id = session_id
                self._mic = MicrophoneCapture(
                    config=self._cfg,
                    on_chunk=lambda chunk, sid=session_id: self._enqueue_chunk(chunk, sid),
                    on_level=lambda lvl, spk, sid=session_id: self._emit_level(lvl, spk, sid),
                    on_error=lambda msg, sid=session_id: self._handle_mic_error(msg, sid),
                )
                self._mic.start()
                self._running = True
                self._starting = False

            self._emit_running(True)
            self._emit_status("Escuchando micrófono (inglés → español)...")
        except Exception as exc:
            should_report = False
            with self._lock:
                if session_id == self._session_id:
                    self._starting = False
                    self._running = False
                    should_report = True
            if should_report:
                self._emit_running(False)
                self._emit_error(f"Error al iniciar el motor local: {exc}")

    def pause(self) -> None:
        with self._lock:
            self._session_id += 1
            self._shutdown_requested = True
            self._starting = False
            was_running = self._running
            self._running = False
            mic = self._mic
            self._mic = None
            self._last_emitted = None

        if mic is not None:
            mic.stop()
        if was_running:
            self._emit_running(False)
        self._emit_status("Pausado (micrófono liberado)")

    def shutdown(self) -> None:
        self.pause()
        with self._lock:
            worker = self._worker
            self._worker = None
        if worker is not None and worker.is_alive():
            self._clear_queue()
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            worker.join(timeout=3.0)

    def _ensure_worker_locked(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="traduccionviva-worker",
                daemon=True,
            )
            self._worker.start()

    def _enqueue_chunk(self, chunk: AudioChunk, session_id: int | None = None) -> None:
        if session_id is not None and session_id != self._active_mic_id:
            return
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Si hubiera backlog extremo, descarta el bloque más viejo para mantener tiempo real.
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                pass

    def _clear_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    @staticmethod
    def _normalize_dedup_key(text: str) -> str:
        return " ".join(text.lower().split()).strip(" .!?,;:-…\"'¡¿")

    def _is_recent_duplicate(self, segment: TranslatedSegment, created_at: float) -> bool:
        en_key = self._normalize_dedup_key(segment.original_en)
        es_key = self._normalize_dedup_key(segment.translated_es)
        now_ts = created_at if created_at > 0 else time.monotonic()
        prev = self._last_emitted
        self._last_emitted = (en_key, es_key, now_ts)
        if prev is None:
            return False
        prev_en, prev_es, prev_ts = prev
        return en_key == prev_en and es_key == prev_es and 0.0 <= (now_ts - prev_ts) < 2.5

    def _worker_loop(self) -> None:
        while True:
            chunk = self._queue.get()
            if chunk is None:
                break
            try:
                if self._running:
                    self._emit_status("Traduciendo...")
                segment = self._translator.process_chunk(chunk)
                if segment is not None and not self._is_recent_duplicate(segment, chunk.created_at):
                    self._on_segment(segment)
                if self._running:
                    self._emit_status("Escuchando micrófono (inglés → español)...")
            except Exception as exc:
                self._emit_error(f"Error durante la traducción: {exc}")

    def _handle_mic_error(self, message: str, session_id: int | None = None) -> None:
        with self._lock:
            if session_id is not None and session_id != self._active_mic_id:
                return
            self._running = False
            self._starting = False
        self._emit_running(False)
        self._emit_error(message)

    def _emit_level(self, level: float, is_speaking: bool, session_id: int | None = None) -> None:
        if session_id is not None and session_id != self._active_mic_id:
            return
        if self._on_level:
            self._on_level(level, is_speaking)

    def _emit_status(self, text: str) -> None:
        if self._on_status:
            self._on_status(text)

    def _emit_error(self, text: str) -> None:
        if self._on_error:
            self._on_error(text)

    def _emit_running(self, running: bool) -> None:
        if self._on_running_changed:
            self._on_running_changed(running)

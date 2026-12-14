"""Pipeline local: transcripción en inglés (faster-whisper) y traducción al español (NLLB-200)."""

from __future__ import annotations

import queue
import re
import threading
import time
from collections import deque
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
from traduccionviva.config import AppConfig, whisper_model_download_hint
from traduccionviva.glossary import (
    WordObservation,
    build_hotwords,
    build_initial_prompt,
    correct_transcript,
    is_prompt_echo,
    parse_correction_rules,
    parse_glossary_terms,
)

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
    corrections: tuple[str, ...] = ()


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
        self._loaded_whisper_model: str | None = None
        self._translator = None
        self._tokenizer = None
        self._recent_context: deque[str] = deque(maxlen=3)
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return (
            self._whisper is not None
            and self._loaded_whisper_model == self._cfg.whisper_model
            and self._translator is not None
            and self._tokenizer is not None
        )

    def reset_context(self) -> None:
        """Limpia el historial de contexto rodante (p. ej. al limpiar pantalla o cambiar junta)."""
        self._recent_context.clear()

    def load(self, on_status: Callable[[str], None] | None = None) -> None:
        with self._lock:
            if self.is_loaded:
                return

            if self._whisper is None or self._loaded_whisper_model != self._cfg.whisper_model:
                model_id = self._cfg.whisper_model
                size_hint = whisper_model_download_hint(model_id)
                if on_status:
                    on_status(
                        f"Cargando modelo de voz local ({model_id}; "
                        f"la primera vez descarga {size_hint})..."
                    )
                from faster_whisper import WhisperModel

                self._whisper = WhisperModel(
                    model_id,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self._cfg.cpu_threads,
                )
                self._loaded_whisper_model = model_id

            if self._translator is None or self._tokenizer is None:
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

    def _run_whisper(
        self,
        audio,
        initial_prompt: str | None,
        hotwords: str | None,
        word_timestamps: bool,
    ) -> tuple[str, list[WordObservation]]:
        beam = max(1, int(self._cfg.whisper_beam_size))
        kwargs: dict[str, object] = {
            "language": self._cfg.source_language,
            "beam_size": beam,
            "best_of": beam,
            "temperature": (0.0, 0.2),
            "no_repeat_ngram_size": 3,
            "vad_filter": True,
            "vad_parameters": {
                "threshold": 0.28,
                "min_silence_duration_ms": 350,
                "speech_pad_ms": 250,
            },
            "condition_on_previous_text": False,
            "word_timestamps": word_timestamps,
        }
        if initial_prompt:
            kwargs["initial_prompt"] = initial_prompt
        if hotwords:
            kwargs["hotwords"] = hotwords

        try:
            segments_iter, _info = self._whisper.transcribe(audio, **kwargs)
            segments = list(segments_iter)
        except Exception:
            if not word_timestamps:
                raise
            # Fallback seguro si algún modelo/segmento falla al alinear timestamps por palabra.
            kwargs["word_timestamps"] = False
            segments_iter, _info = self._whisper.transcribe(audio, **kwargs)
            segments = list(segments_iter)

        raw_parts: list[str] = []
        word_obs: list[WordObservation] = []
        for seg in segments:
            text_piece = (seg.text or "").strip()
            if text_piece:
                raw_parts.append(text_piece)
            seg_words = getattr(seg, "words", None)
            if seg_words:
                for w in seg_words:
                    w_text = (getattr(w, "word", "") or "").strip()
                    if w_text:
                        w_prob = float(getattr(w, "probability", 1.0))
                        word_obs.append(WordObservation(text=w_text, probability=w_prob))

        return " ".join(raw_parts), word_obs

    def transcribe_english_with_details(self, chunk: AudioChunk) -> tuple[str, tuple[str, ...]]:
        """Transcribe inglés aplicando contexto rodante, hotwords y corrección fonética."""
        if self._whisper is None:
            raise RuntimeError("El modelo Whisper no está cargado.")
        audio = pcm16_to_float32(chunk.pcm_bytes)
        if audio.size < int(self._cfg.sample_rate * 0.25):
            return "", ()
        audio = normalize_audio_gain(audio)

        glossary_terms = parse_glossary_terms(self._cfg.glossary_text)
        correction_rules = parse_correction_rules(self._cfg.correction_rules_text)
        recent = list(self._recent_context) if self._cfg.use_rolling_context else []
        initial_prompt = build_initial_prompt(glossary_terms, recent)
        hotwords = build_hotwords(glossary_terms)
        want_word_timestamps = bool(self._cfg.phonetic_correction_enabled and glossary_terms)

        raw_text, word_obs = self._run_whisper(
            audio,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            word_timestamps=want_word_timestamps,
        )
        cleaned = clean_whisper_text(raw_text)
        if not cleaned or is_prompt_echo(cleaned, initial_prompt):
            return "", ()

        corrected = correct_transcript(
            cleaned,
            glossary_terms=glossary_terms,
            correction_rules=correction_rules,
            words=word_obs or None,
            phonetic_enabled=self._cfg.phonetic_correction_enabled,
            confidence_threshold=self._cfg.phonetic_confidence_threshold,
        )
        final_text = clean_whisper_text(corrected.text)
        if not final_text:
            return "", ()

        if self._cfg.use_rolling_context:
            self._recent_context.append(final_text)

        corr_notes = tuple(f"{ev.source} → {ev.replacement}" for ev in corrected.events)
        return final_text, corr_notes

    def transcribe_english(self, chunk: AudioChunk) -> str:
        text, _notes = self.transcribe_english_with_details(chunk)
        return text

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
        text_en, corr_notes = self.transcribe_english_with_details(chunk)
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
            corrections=corr_notes,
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

    def set_whisper_model(self, model_id: str) -> None:
        clean_id = model_id.strip()
        if not clean_id or clean_id == self._cfg.whisper_model:
            return
        was_active = self._running or self._starting
        if was_active:
            self.pause()
        self._cfg.whisper_model = clean_id
        if was_active:
            self.start()

    def set_sensitivity(self, sensitivity: int) -> None:
        self._cfg.sensitivity = max(1, min(10, int(sensitivity)))
        self._cfg.min_rms_threshold = sensitivity_to_threshold(self._cfg.sensitivity)

    def set_glossary_settings(
        self,
        glossary_text: str,
        correction_rules_text: str,
        phonetic_enabled: bool,
        use_rolling_context: bool,
    ) -> None:
        """Actualiza glosario, reglas y contexto en caliente sin reiniciar la captura."""
        self._cfg.glossary_text = glossary_text
        self._cfg.correction_rules_text = correction_rules_text
        self._cfg.phonetic_correction_enabled = phonetic_enabled
        self._cfg.use_rolling_context = use_rolling_context

    def reset_context(self) -> None:
        if hasattr(self._translator, "reset_context"):
            self._translator.reset_context()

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
            self._emit_status(self._listening_status_text())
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

    def _listening_status_text(self) -> str:
        if self._cfg.input_device and self._cfg.input_device.startswith("pw-sink:"):
            return f"Escuchando audio del sistema ({self._cfg.whisper_model} · EN → ES)..."
        return f"Escuchando micrófono ({self._cfg.whisper_model} · EN → ES)..."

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
        self._emit_status("Pausado (audio liberado)")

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
                    self._emit_status(self._listening_status_text())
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

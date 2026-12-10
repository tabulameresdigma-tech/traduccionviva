"""Configuración central de TraduccionViva."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AppConfig:
    """Parámetros de captura de audio, modelos locales e interfaz."""

    sample_rate: int = 16_000
    channels: int = 1
    frame_ms: int = 100

    # Modelos locales (CTranslate2 / Hugging Face cache)
    whisper_model: str = "small.en"
    translator_model: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
    source_language: str = "en"
    target_language: str = "es"
    nllb_source_lang: str = "eng_Latn"
    nllb_target_lang: str = "spa_Latn"
    cpu_threads: int = 6

    # Segmentación inteligente de voz (VAD por energía + pausas)
    pre_speech_ms: int = 300
    min_speech_sec: float = 0.35
    silence_to_flush_sec: float = 0.55
    soft_max_chunk_sec: float = 4.0
    hard_max_chunk_sec: float = 6.0
    sensitivity: int = 7  # 1 (menos sensible) a 10 (máxima sensibilidad)
    min_rms_threshold: float = 0.003

    # Dispositivo e interfaz
    input_device: str | None = None
    show_original_text: bool = True
    font_size: int = 18

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * self.channels * 2  # PCM 16-bit

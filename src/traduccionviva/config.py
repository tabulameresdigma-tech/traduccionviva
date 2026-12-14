"""Configuración central de TraduccionViva."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from traduccionviva.glossary import load_user_settings, save_user_settings

# Modelos locales de faster-whisper (CTranslate2 int8) ordenados de menor a mayor precisión.
WHISPER_MODEL_PRESETS: tuple[tuple[str, str, str], ...] = (
    ("small.en", "Rápido · small.en (~250 MB)", "~250 MB"),
    ("distil-medium.en", "Equilibrado · distil-medium.en (~400 MB)", "~400 MB"),
    ("medium.en", "Precisión inglés · medium.en (~750 MB)", "~750 MB"),
    ("distil-large-v3.5", "Recomendado acentos · distil-large-v3.5 (~750 MB)", "~750 MB"),
    ("large-v3-turbo", "Máxima precisión acentos · large-v3-turbo (~800 MB)", "~800 MB"),
)

_MODEL_SIZE_BY_ID: dict[str, str] = {m_id: size for m_id, _label, size in WHISPER_MODEL_PRESETS}


def whisper_model_download_hint(model_id: str) -> str:
    return _MODEL_SIZE_BY_ID.get(model_id, "~500 MB")


@dataclass(slots=True)
class AppConfig:
    """Parámetros de captura de audio, modelos locales, glosario e interfaz."""

    sample_rate: int = 16_000
    channels: int = 1
    frame_ms: int = 100

    # Modelos locales (CTranslate2 / Hugging Face cache)
    whisper_model: str = "distil-large-v3.5"
    whisper_beam_size: int = 4
    translator_model: str = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
    source_language: str = "en"
    target_language: str = "es"
    nllb_source_lang: str = "eng_Latn"
    nllb_target_lang: str = "spa_Latn"
    cpu_threads: int = 6

    # Contexto, glosario y comparador fonético local
    use_rolling_context: bool = True
    phonetic_correction_enabled: bool = True
    phonetic_confidence_threshold: float = 0.72
    glossary_text: str = ""
    correction_rules_text: str = ""

    # Segmentación inteligente de voz (VAD por energía + pausas)
    pre_speech_ms: int = 300
    min_speech_sec: float = 0.35
    silence_to_flush_sec: float = 0.60
    soft_max_chunk_sec: float = 4.5
    hard_max_chunk_sec: float = 7.0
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

    @classmethod
    def load_with_user_settings(cls, path: Path | None = None) -> AppConfig:
        """Crea AppConfig aplicando las preferencias persistidas del usuario."""
        cfg = cls()
        saved = load_user_settings(path)
        if not saved:
            return cfg

        if isinstance(saved.get("whisper_model"), str) and saved["whisper_model"].strip():
            cfg.whisper_model = str(saved["whisper_model"]).strip()
        if isinstance(saved.get("whisper_beam_size"), int):
            cfg.whisper_beam_size = max(1, min(8, int(saved["whisper_beam_size"])))
        if isinstance(saved.get("use_rolling_context"), bool):
            cfg.use_rolling_context = saved["use_rolling_context"]
        if isinstance(saved.get("phonetic_correction_enabled"), bool):
            cfg.phonetic_correction_enabled = saved["phonetic_correction_enabled"]
        if isinstance(saved.get("glossary_text"), str):
            cfg.glossary_text = saved["glossary_text"]
        if isinstance(saved.get("correction_rules_text"), str):
            cfg.correction_rules_text = saved["correction_rules_text"]
        if isinstance(saved.get("sensitivity"), int):
            cfg.sensitivity = max(1, min(10, int(saved["sensitivity"])))
            # Recalcula min_rms_threshold de forma consistente con la escala de audio.py
            cfg.min_rms_threshold = round(
                0.022 * ((0.0012 / 0.022) ** ((cfg.sensitivity - 1) / 9.0)), 5
            )
        if isinstance(saved.get("show_original_text"), bool):
            cfg.show_original_text = saved["show_original_text"]
        if isinstance(saved.get("font_size"), int):
            cfg.font_size = max(12, min(36, int(saved["font_size"])))
        if saved.get("input_device") is None or isinstance(saved.get("input_device"), str):
            cfg.input_device = saved.get("input_device")  # type: ignore[assignment]
        return cfg

    def save_user_settings(self, path: Path | None = None) -> bool:
        """Persiste preferencias editables por el usuario."""
        payload: dict[str, object] = {
            "whisper_model": self.whisper_model,
            "whisper_beam_size": self.whisper_beam_size,
            "use_rolling_context": self.use_rolling_context,
            "phonetic_correction_enabled": self.phonetic_correction_enabled,
            "glossary_text": self.glossary_text,
            "correction_rules_text": self.correction_rules_text,
            "sensitivity": self.sensitivity,
            "show_original_text": self.show_original_text,
            "font_size": self.font_size,
            "input_device": self.input_device,
        }
        return save_user_settings(payload, path)

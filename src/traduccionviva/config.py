"""Configuración central de TraduccionViva."""

from dataclasses import dataclass


@dataclass(slots=True)
class AppConfig:
    sample_rate: int = 16_000
    channels: int = 1
    whisper_model: str = "small.en"
    source_language: str = "en"
    target_language: str = "es"
    show_original_text: bool = True

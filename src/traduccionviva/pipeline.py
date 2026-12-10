"""Pipeline local: transcripción en inglés (STT) y traducción al español."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class TranslatedSegment:
    """Resultado de transcribir y traducir un bloque de audio."""

    original_en: str
    translated_es: str

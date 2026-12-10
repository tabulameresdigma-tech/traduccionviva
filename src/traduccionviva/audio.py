"""Captura de audio desde el micrófono (PipeWire) y segmentación por voz (VAD)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AudioChunk:
    """Segmento de audio PCM 16-bit mono listo para transcribir."""

    pcm_bytes: bytes
    sample_rate: int = 16_000

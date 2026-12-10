"""Interfaz de escritorio de TraduccionViva (pendiente de implementar con PySide6)."""

from __future__ import annotations

from traduccionviva.config import AppConfig


def launch_ui(config: AppConfig | None = None) -> int:
    cfg = config or AppConfig()
    print(
        f"TraduccionViva workspace listo "
        f"(modelo={cfg.whisper_model}, {cfg.source_language}->{cfg.target_language})."
    )
    return 0

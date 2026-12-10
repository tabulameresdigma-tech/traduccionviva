# TraduccionViva

Aplicación de escritorio **100% local** en Python que escucha una plática en inglés desde el micrófono y muestra la traducción al español en vivo (solo texto, sin voz), con controles claros para iniciar, pausar, limpiar y guardar la transcripción.

## Arquitectura prevista

```text
Micrófono (PipeWire)
   │
   ▼
Captura + VAD (cortes inteligentes por frase)
   │
   ▼
STT local en inglés (faster-whisper)
   │
   ▼
Traductor neuronal local EN → ES (CTranslate2 / Opus-MT)
   │
   ▼
Ventana de escritorio (PySide6 / Qt6) con autoscroll y controles
```

## Estructura del proyecto

- `src/traduccionviva/config.py` — Configuración de audio, modelos y UI.
- `src/traduccionviva/audio.py` — Captura del micrófono vía PipeWire y detección de voz.
- `src/traduccionviva/pipeline.py` — Transcripción local en inglés y traducción al español.
- `src/traduccionviva/ui.py` — Ventana de escritorio para ver y controlar la sesión.
- `tests/` — Pruebas automáticas con `pytest`.

## Desarrollo local

Este proyecto usa [`uv`](https://docs.astral.sh/uv/) con Python 3.12:

```bash
# Crear/sincronizar entorno virtual y dependencias
uv sync

# Ejecutar la aplicación
uv run traduccionviva

# Correr pruebas y linter
uv run pytest
uv run ruff check .
```

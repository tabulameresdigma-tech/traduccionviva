# TraduccionViva

Aplicación de escritorio **100% local y gratuita** en Python que escucha una plática en inglés desde tu micrófono y muestra la traducción al español en vivo (solo texto, sin voz), con controles claros para iniciar, pausar, limpiar y guardar la transcripción.

## Cómo funciona

```text
Micrófono (PipeWire / pw-record)
   │
   ▼
SpeechSegmenter (VAD adaptativo + cortes naturales por frase)
   │
   ▼
STT local en inglés (faster-whisper · small.en · int8)
   │
   ▼
Traductor neuronal local EN → ES (NLLB-200 distilled 600M · CTranslate2 int8)
   │
   ▼
Ventana de escritorio (PySide6 / Qt6) sincronizada con el tema de Omarchy
```

## Atajos de teclado

| Atajo | Acción |
| --- | --- |
| `Ctrl + Space` | Iniciar / Pausar escucha (libera el micrófono al pausar) |
| `Ctrl + L` | Limpiar texto en pantalla |
| `Ctrl + S` | Guardar transcripción como `.txt` |
| `Ctrl + Q` | Cerrar la app y liberar el micrófono |

## Estructura del proyecto

- `src/traduccionviva/config.py` — Configuración de audio, modelos y UI.
- `src/traduccionviva/audio.py` — Captura del micrófono vía PipeWire (`pw-record`) y segmentación inteligente por pausas.
- `src/traduccionviva/pipeline.py` — Inferencia local en segundo plano (`faster-whisper` + `NLLB-200` en `ctranslate2`).
- `src/traduccionviva/ui.py` — Ventana de escritorio PySide6 con medidor de micrófono, autoscroll y exportación a `.txt`.
- `tests/` — Pruebas automáticas con `pytest` (incluyendo pruebas de ventana en modo offscreen).

## Desarrollo local

Este proyecto usa [`uv`](https://docs.astral.sh/uv/) con Python 3.12:

```bash
# Instalar/sincronizar entorno virtual y dependencias
uv sync

# Ejecutar la aplicación
uv run traduccionviva

# Correr pruebas y linter
uv run pytest
uv run ruff check .
```

> La primera vez que presiones **Iniciar**, los modelos locales (`small.en` y `NLLB-200`) se descargan automáticamente en `~/.cache/huggingface` y quedan guardados para usarse sin internet ni costos adicionales.

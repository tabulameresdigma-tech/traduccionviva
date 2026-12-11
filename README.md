# TraduccionViva

Aplicación de escritorio **100% local y gratuita** en Python que escucha una plática en inglés desde tu micrófono y muestra la traducción al español en vivo (solo texto, sin voz), con controles claros para iniciar, pausar, limpiar y guardar la transcripción.

## Descarga rápida para Windows (`.exe`)

Si usas **Windows 10 / 11**, no necesitas instalar Python:

1. Entra a la pestaña **[Releases](https://github.com/tabulameresdigma-tech/traduccionviva/releases)** del repositorio.
2. Descarga **`TraduccionViva.exe`** y ejecútalo con doble clic.
   > *Nota:* La primera vez Windows SmartScreen puede mostrar un aviso porque el ejecutable no tiene certificado de pago. Haz clic en **Más información → Ejecutar de todas formas**.
3. Presiona **▶ Iniciar**. La primera vez descargará automáticamente los modelos locales de voz y traducción (~850 MB) a tu caché de usuario; después funciona **100% local y sin internet**.

## Cómo funciona

```text
Micrófono (PipeWire en Linux · PortAudio/sounddevice en Windows)
   │
   ▼
SpeechSegmenter (VAD adaptativo + cortes naturales por frase + ganancia automática)
   │
   ▼
STT local en inglés (faster-whisper · small.en · int8)
   │
   ▼
Traductor neuronal local EN → ES (NLLB-200 distilled 600M · CTranslate2 int8)
   │
   ▼
Ventana de escritorio (PySide6 / Qt6) con autoscroll automático y exportación a .txt
```

## Atajos de teclado

| Atajo | Acción |
| --- | --- |
| `Ctrl + Space` | Iniciar / Pausar escucha (libera el micrófono al pausar) |
| `Ctrl + L` | Limpiar texto en pantalla |
| `Ctrl + S` | Guardar transcripción como `.txt` |
| `Ctrl + Q` | Cerrar la app y liberar el micrófono |

## Desarrollo local (Linux / Windows / macOS)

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

### Publicar una nueva versión `.exe` automáticamente

Al subir un tag `v*` a GitHub, el workflow [release-windows.yml](.github/workflows/release-windows.yml) corre las pruebas en `windows-latest`, compila un único `TraduccionViva.exe` y lo publica en **Releases**:

```bash
git tag v0.2.0
git push origin v0.2.0
```

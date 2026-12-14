"""Captura de audio desde el micrófono (PipeWire) y segmentación por voz (VAD)."""

from __future__ import annotations

import json
import math
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from traduccionviva.config import AppConfig

PIPEWIRE_SINK_PREFIX = "pw-sink:"
PIPEWIRE_DEFAULT_SINK_TOKEN = "pw-sink:__default__"

_LOOPBACK_NAME_HINTS = (
    "stereo mix",
    "mezcla estéreo",
    "mezcla estereo",
    "loopback",
    "monitor",
    "what u hear",
    "cable output",
    "vb-audio",
    "blackhole",
)


@dataclass(slots=True)
class AudioDevice:
    """Dispositivo de entrada de audio (micrófono o loopback del sistema)."""

    node_name: str
    description: str
    is_loopback: bool = False


@dataclass(slots=True)
class AudioChunk:
    """Segmento de audio PCM 16-bit mono listo para transcribir."""

    pcm_bytes: bytes
    sample_rate: int = 16_000
    created_at: float = 0.0

    @property
    def duration_sec(self) -> float:
        return len(self.pcm_bytes) / (self.sample_rate * 2)


def pcm16_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convierte audio PCM signed 16-bit little-endian a float32 normalizado [-1, 1]."""
    if not pcm_bytes:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def compute_rms(pcm_bytes: bytes) -> float:
    """Calcula la energía RMS normalizada en [0.0, 1.0]."""
    if len(pcm_bytes) < 2:
        return 0.0
    arr = pcm16_to_float32(pcm_bytes)
    if arr.size == 0:
        return 0.0
    return float(math.sqrt(float(np.mean(arr * arr))))


def sensitivity_to_threshold(sensitivity: int) -> float:
    """Convierte sensibilidad de UI (1..10) a umbral mínimo RMS."""
    clamped = max(1, min(10, int(sensitivity)))
    # Escala exponencial suave: 1 -> 0.022 (ruidoso), 7 -> 0.003, 10 -> 0.0012 (máxima).
    return round(0.022 * ((0.0012 / 0.022) ** ((clamped - 1) / 9.0)), 5)


def normalize_audio_gain(
    audio: np.ndarray,
    target_peak: float = 0.7,
    max_gain: float = 15.0,
    min_peak: float = 0.002,
) -> np.ndarray:
    """Amplifica audio débil de micrófono a un rango óptimo para Whisper sin saturar."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < min_peak or peak >= target_peak:
        return audio
    gain = min(max_gain, target_peak / peak)
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32, copy=False)


def _use_pipewire() -> bool:
    """Usa PipeWire nativo en Linux cuando está disponible; en Windows/macOS usa sounddevice."""
    return sys.platform.startswith("linux") and bool(shutil.which("pw-record"))


def _list_pipewire_devices() -> list[AudioDevice]:
    """Lista salidas del sistema (loopback/monitor) y micrófonos en PipeWire usando pw-dump."""
    if not shutil.which("pw-dump"):
        return []
    try:
        res = subprocess.run(
            ["pw-dump"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode != 0 or not res.stdout:
            return []
        nodes = json.loads(res.stdout)
    except Exception:
        return []

    sinks: list[AudioDevice] = []
    sources: list[AudioDevice] = []
    seen_sinks: set[str] = set()
    seen_sources: set[str] = set()

    for obj in nodes:
        if obj.get("type") != "PipeWire:Interface:Node":
            continue
        props = (obj.get("info") or {}).get("props") or {}
        media_class = props.get("media.class")
        if media_class not in ("Audio/Source", "Audio/Sink"):
            continue
        node_name = str(props.get("node.name") or "").strip()
        if not node_name:
            continue
        desc = str(
            props.get("node.description")
            or props.get("node.nick")
            or props.get("device.description")
            or node_name
        ).strip()

        if media_class == "Audio/Sink":
            if node_name in seen_sinks:
                continue
            seen_sinks.add(node_name)
            sinks.append(
                AudioDevice(
                    node_name=f"{PIPEWIRE_SINK_PREFIX}{node_name}",
                    description=f"🔊 Audio del sistema: {desc}",
                    is_loopback=True,
                )
            )
        else:
            if node_name in seen_sources:
                continue
            seen_sources.add(node_name)
            sources.append(
                AudioDevice(
                    node_name=node_name,
                    description=f"🎤 {desc}",
                    is_loopback=False,
                )
            )

    sinks.sort(key=lambda d: d.description.lower())
    sources.sort(key=lambda d: d.description.lower())

    devices: list[AudioDevice] = []
    if sinks:
        devices.append(
            AudioDevice(
                node_name=PIPEWIRE_DEFAULT_SINK_TOKEN,
                description="🔊 Audio del sistema (salida predeterminada — ideal juntas)",
                is_loopback=True,
            )
        )
        devices.extend(sinks)
    devices.extend(sources)
    return devices


def _list_sounddevice_devices() -> list[AudioDevice]:
    """Lista entradas multiplataforma (Windows/macOS/Linux) vía PortAudio/sounddevice."""
    try:
        import sounddevice as sd

        all_devs = sd.query_devices()
        default_hostapi = sd.default.hostapi
    except Exception:
        return []

    loopbacks: list[AudioDevice] = []
    mics: list[AudioDevice] = []
    seen_names: set[str] = set()
    for idx, info in enumerate(all_devs):
        if int(info.get("max_input_channels") or 0) <= 0:
            continue
        # En Windows evita duplicados entre MME / DirectSound / WASAPI / WDM-KS.
        if default_hostapi is not None and info.get("hostapi") != default_hostapi:
            continue
        name = str(info.get("name") or f"Micrófono {idx}").strip()
        if name in seen_names:
            continue
        seen_names.add(name)
        lowered = name.lower()
        is_loop = any(hint in lowered for hint in _LOOPBACK_NAME_HINTS)
        if is_loop:
            loopbacks.append(
                AudioDevice(
                    node_name=f"sd:{idx}",
                    description=f"🔊 Audio del sistema: {name}",
                    is_loopback=True,
                )
            )
        else:
            mics.append(
                AudioDevice(
                    node_name=f"sd:{idx}",
                    description=f"🎤 {name}",
                    is_loopback=False,
                )
            )

    return loopbacks + mics


def build_pipewire_record_cmd(config: AppConfig) -> list[str]:
    """Construye el comando `pw-record` soportando micrófonos y monitores de salida (loopback)."""
    cmd = ["pw-record"]
    target = config.input_device
    if target == PIPEWIRE_DEFAULT_SINK_TOKEN:
        cmd.extend(["-P", "{ stream.capture.sink=true }"])
    elif target and target.startswith(PIPEWIRE_SINK_PREFIX):
        sink_node = target[len(PIPEWIRE_SINK_PREFIX) :]
        cmd.extend(["-P", "{ stream.capture.sink=true }"])
        if sink_node:
            cmd.extend(["--target", sink_node])
    elif target:
        cmd.extend(["--target", target])

    cmd.extend(
        [
            "--raw",
            "--format",
            "s16",
            "--rate",
            str(config.sample_rate),
            "--channels",
            str(config.channels),
            "-",
        ]
    )
    return cmd


def list_input_devices() -> list[AudioDevice]:
    """Lista los micrófonos disponibles según el sistema operativo."""
    if _use_pipewire():
        pw_devs = _list_pipewire_devices()
        if pw_devs:
            return pw_devs
    return _list_sounddevice_devices()


class SpeechSegmenter:
    """Agrupa frames de micrófono en frases cortas listas para transcribir en vivo."""

    def __init__(self, config: AppConfig) -> None:
        self._cfg = config
        self._frame_sec = config.frame_ms / 1000.0
        pre_frames = max(1, round(config.pre_speech_ms / config.frame_ms))

        self._pre_buffer: deque[bytes] = deque(maxlen=pre_frames)
        self._active_frames: list[bytes] = []
        self._active_rms: list[float] = []

        self._noise_floor: float = config.min_rms_threshold * 0.4
        self._in_speech: bool = False
        self._speech_frames: int = 0
        self._trailing_silence_frames: int = 0
        self._last_level: float = 0.0

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    @property
    def last_level(self) -> float:
        return self._last_level

    @property
    def threshold(self) -> float:
        return max(self._cfg.min_rms_threshold, self._noise_floor * 2.6)

    @property
    def keep_threshold(self) -> float:
        return self.threshold * 0.65

    def reset(self) -> None:
        self._pre_buffer.clear()
        self._active_frames.clear()
        self._active_rms.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._trailing_silence_frames = 0
        self._last_level = 0.0

    def push_frame(self, pcm_bytes: bytes) -> list[AudioChunk]:
        """Procesa un frame PCM16 y devuelve 0 o más bloques listos para transcribir."""
        rms = compute_rms(pcm_bytes)
        # Escala visual logarítmica suave en [0.0, 1.0] calibrada para niveles reales de micrófono.
        self._last_level = min(1.0, math.sqrt(min(1.0, rms * 18.0)))

        start_thresh = self.threshold
        active_thresh = self.keep_threshold if self._in_speech else start_thresh
        is_voiced = rms >= active_thresh
        emitted: list[AudioChunk] = []

        if not self._in_speech:
            if is_voiced:
                self._in_speech = True
                self._active_frames = list(self._pre_buffer)
                self._active_rms = [self._noise_floor] * len(self._active_frames)
                self._active_frames.append(pcm_bytes)
                self._active_rms.append(rms)
                self._speech_frames = 1
                self._trailing_silence_frames = 0
            else:
                self._pre_buffer.append(pcm_bytes)
                # Adapta el piso de ruido solo por debajo del umbral para no "tragarse" voz baja.
                capped_rms = min(rms, self._cfg.min_rms_threshold * 0.75)
                self._noise_floor = 0.92 * self._noise_floor + 0.08 * capped_rms
            return emitted

        # Ya estamos dentro de un segmento hablado.
        self._active_frames.append(pcm_bytes)
        self._active_rms.append(rms)

        if is_voiced:
            self._speech_frames += 1
            self._trailing_silence_frames = 0
        else:
            self._trailing_silence_frames += 1

        speech_sec = self._speech_frames * self._frame_sec
        silence_sec = self._trailing_silence_frames * self._frame_sec
        total_sec = len(self._active_frames) * self._frame_sec

        # Caso A: pausa natural tras hablar suficiente.
        if silence_sec >= self._cfg.silence_to_flush_sec:
            if speech_sec >= self._cfg.min_speech_sec:
                emitted.append(self._emit_all())
            else:
                self._clear_active()
            return emitted

        # Caso B: el ponente habla largo y aparece una micro-pausa tras soft_max_chunk_sec.
        if total_sec >= self._cfg.soft_max_chunk_sec and not is_voiced:
            emitted.append(self._emit_all())
            return emitted

        # Caso C: habla continua sin pausas -> cortar en el punto más silencioso del último segundo.
        if total_sec >= self._cfg.hard_max_chunk_sec:
            emitted.append(self._emit_at_quietest_tail())
            return emitted

        return emitted

    def flush(self) -> AudioChunk | None:
        """Entrega el audio pendiente si supera la duración mínima (al pausar o detener)."""
        if not self._in_speech:
            return None
        speech_sec = self._speech_frames * self._frame_sec
        if speech_sec < self._cfg.min_speech_sec:
            self._clear_active()
            return None
        return self._emit_all()

    def _clear_active(self) -> None:
        self._active_frames.clear()
        self._active_rms.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._trailing_silence_frames = 0

    def _emit_all(self) -> AudioChunk:
        chunk = AudioChunk(
            pcm_bytes=b"".join(self._active_frames),
            sample_rate=self._cfg.sample_rate,
            created_at=time.monotonic(),
        )
        # Conserva los últimos frames como contexto pre-speech para la siguiente frase.
        for frame in self._active_frames[-self._pre_buffer.maxlen :]:
            self._pre_buffer.append(frame)
        self._clear_active()
        return chunk

    def _emit_at_quietest_tail(self) -> AudioChunk:
        tail_window = max(2, round(1.0 / self._frame_sec))
        n = len(self._active_frames)
        start_search = max(1, n - tail_window)
        # Busca el frame con menor RMS dentro del último segundo para evitar cortar a media palabra.
        split_idx = min(range(start_search, n), key=lambda i: self._active_rms[i]) + 1

        head_frames = self._active_frames[:split_idx]
        tail_frames = self._active_frames[split_idx:]
        tail_rms = self._active_rms[split_idx:]

        chunk = AudioChunk(
            pcm_bytes=b"".join(head_frames),
            sample_rate=self._cfg.sample_rate,
            created_at=time.monotonic(),
        )

        if tail_frames:
            self._active_frames = tail_frames
            self._active_rms = tail_rms
            self._in_speech = True
            self._speech_frames = len(tail_frames)
            self._trailing_silence_frames = 0
        else:
            self._clear_active()
        return chunk


def _read_exact(stream, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        piece = stream.read(size - len(buf))
        if not piece:
            return b""
        buf.extend(piece)
    return bytes(buf)


def _parse_sounddevice_id(input_device: str | None) -> int | None:
    if not input_device:
        return None
    if input_device.startswith("sd:"):
        raw = input_device[3:]
        return int(raw) if raw.isdigit() else None
    return int(input_device) if input_device.isdigit() else None


class MicrophoneCapture:
    """Captura continua de micrófono (PipeWire en Linux, PortAudio/sounddevice en Windows/macOS)."""

    def __init__(
        self,
        config: AppConfig,
        on_chunk: Callable[[AudioChunk], None],
        on_level: Callable[[float, bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._cfg = config
        self._on_chunk = on_chunk
        self._on_level = on_level
        self._on_error = on_error

        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self.is_running:
                return
            self._stop_event.clear()

            use_pw = _use_pipewire() and not (
                self._cfg.input_device and self._cfg.input_device.startswith("sd:")
            )
            if use_pw:
                self._start_pipewire_locked()
            else:
                self._thread = threading.Thread(
                    target=self._run_sounddevice_loop,
                    name="traduccionviva-mic-sd",
                    daemon=True,
                )
                self._thread.start()

    def _start_pipewire_locked(self) -> None:
        cmd = build_pipewire_record_cmd(self._cfg)

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            if self._on_error:
                self._on_error(f"No se pudo abrir el micrófono: {exc}")
            return

        self._thread = threading.Thread(
            target=self._run_pipewire_loop,
            name="traduccionviva-mic-pw",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            proc = self._proc
            self._proc = None
            thread = self._thread
            self._thread = None

        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _run_pipewire_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return

        segmenter = SpeechSegmenter(self._cfg)
        frame_bytes = self._cfg.frame_bytes

        try:
            while not self._stop_event.is_set():
                frame = _read_exact(proc.stdout, frame_bytes)
                if not frame:
                    if not self._stop_event.is_set():
                        err = ""
                        if proc.stderr is not None:
                            try:
                                err = proc.stderr.read().decode("utf-8", errors="ignore").strip()
                            except Exception:
                                err = ""
                        if self._on_error:
                            self._on_error(
                                err or "Se interrumpió la captura del micrófono (pw-record)."
                            )
                    break

                chunks = segmenter.push_frame(frame)
                if self._on_level:
                    self._on_level(segmenter.last_level, segmenter.is_speaking)
                for chunk in chunks:
                    self._on_chunk(chunk)

            # Si el usuario pausó a mitad de una frase, procesa lo último hablado.
            tail = segmenter.flush()
            if tail is not None:
                self._on_chunk(tail)
        finally:
            if self._on_level:
                self._on_level(0.0, False)

    def _run_sounddevice_loop(self) -> None:
        try:
            import sounddevice as sd
        except Exception as exc:
            if self._on_error:
                self._on_error(f"No se pudo inicializar el motor de audio (sounddevice): {exc}")
            return

        segmenter = SpeechSegmenter(self._cfg)
        frame_bytes = self._cfg.frame_bytes
        device_idx = _parse_sounddevice_id(self._cfg.input_device)
        raw_queue: queue.Queue[bytes] = queue.Queue(maxsize=64)

        def _audio_callback(indata, _frames, _time_info, _status) -> None:
            if self._stop_event.is_set():
                return
            data = bytes(indata)
            if not data:
                return
            try:
                raw_queue.put_nowait(data)
            except queue.Full:
                try:
                    raw_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    raw_queue.put_nowait(data)
                except queue.Full:
                    pass

        pending = bytearray()

        try:
            # blocksize=0 permite a PortAudio usar el buffer nativo del driver de Windows
            # (MME/DirectSound/WASAPI), evitando desajustes de tamaño de bloque o repetición
            # de buffers, y el callback evita que stop() quede bloqueado en stream.read().
            with sd.RawInputStream(
                samplerate=self._cfg.sample_rate,
                channels=self._cfg.channels,
                dtype="int16",
                blocksize=0,
                device=device_idx,
                callback=_audio_callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        piece = raw_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    pending.extend(piece)
                    while len(pending) >= frame_bytes and not self._stop_event.is_set():
                        frame = bytes(pending[:frame_bytes])
                        del pending[:frame_bytes]
                        chunks = segmenter.push_frame(frame)
                        if self._on_level:
                            self._on_level(segmenter.last_level, segmenter.is_speaking)
                        for chunk in chunks:
                            self._on_chunk(chunk)

            tail = segmenter.flush()
            if tail is not None:
                self._on_chunk(tail)
        except Exception as exc:
            if not self._stop_event.is_set() and self._on_error:
                self._on_error(f"No se pudo capturar el micrófono: {exc}")
        finally:
            if self._on_level:
                self._on_level(0.0, False)

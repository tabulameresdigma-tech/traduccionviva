"""Ventana de escritorio en PySide6 (Qt6) para TraduccionViva."""

from __future__ import annotations

import html
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from traduccionviva.audio import list_input_devices
from traduccionviva.config import AppConfig
from traduccionviva.pipeline import LiveTranslationEngine, TranslatedSegment

_OMARCHY_COLORS_PATH = (
    Path.home() / ".local" / "state" / "omarchy" / "current" / "theme" / "colors.toml"
)
_COLOR_LINE_RE = re.compile(r'^\s*([a-zA-Z0-9_]+)\s*=\s*"?(#[0-9a-fA-F]{6})"?')


@dataclass(slots=True)
class ThemePalette:
    background: str = "#14161c"
    surface: str = "#1c2029"
    border: str = "#2d3342"
    foreground: str = "#eceff4"
    muted: str = "#939db2"
    accent: str = "#5cc8ff"
    accent_fg: str = "#0b1117"
    danger: str = "#ef6c77"
    success: str = "#68d391"


def _hex_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _blend_hex(base: str, target: str, factor: float) -> str:
    b = base.lstrip("#")
    t = target.lstrip("#")
    br, bg, bb = int(b[0:2], 16), int(b[2:4], 16), int(b[4:6], 16)
    tr, tg, tb = int(t[0:2], 16), int(t[2:4], 16), int(t[4:6], 16)
    r = int(br + (tr - br) * factor)
    g = int(bg + (tg - bg) * factor)
    bl = int(bb + (tb - bb) * factor)
    return f"#{r:02x}{g:02x}{bl:02x}"


def load_omarchy_palette(colors_path: Path = _OMARCHY_COLORS_PATH) -> ThemePalette:
    """Lee los colores del tema activo de Omarchy si existe; si no, usa paleta oscura."""
    palette = ThemePalette()
    if not colors_path.exists():
        return palette

    found: dict[str, str] = {}
    try:
        for line in colors_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            match = _COLOR_LINE_RE.match(line)
            if match:
                found[match.group(1)] = match.group(2)
    except OSError:
        return palette

    bg = found.get("background", palette.background)
    fg = found.get("foreground", palette.foreground)
    accent = found.get("accent", palette.accent)
    is_light = _hex_luminance(bg) > 0.55

    surface = _blend_hex(bg, "#000000" if is_light else "#ffffff", 0.06)
    border = _blend_hex(bg, fg, 0.16)
    muted = _blend_hex(fg, bg, 0.42)
    accent_fg = "#111318" if _hex_luminance(accent) > 0.52 else "#ffffff"

    return ThemePalette(
        background=bg,
        surface=surface,
        border=border,
        foreground=fg,
        muted=muted,
        accent=accent,
        accent_fg=accent_fg,
        danger=found.get("color1", palette.danger),
        success=found.get("color2", palette.success),
    )


def format_transcript_plain(
    segments: list[TranslatedSegment],
    include_original: bool = True,
) -> str:
    """Exporta los segmentos a texto plano limpio listo para guardar en .txt."""
    lines: list[str] = []
    for seg in segments:
        prefix = f"[{seg.timestamp}] " if seg.timestamp else ""
        lines.append(f"{prefix}{seg.translated_es}")
        if include_original and seg.original_en:
            lines.append(f"    EN: {seg.original_en}")
        lines.append("")
    return "\n".join(lines).strip() + ("\n" if lines else "")


def render_segments_html(
    segments: list[TranslatedSegment],
    palette: ThemePalette,
    font_size: int,
    show_original: bool,
) -> str:
    """Construye el HTML de la vista de lectura en vivo."""
    if not segments:
        return (
            f"<div style='color:{palette.muted}; font-size:{max(14, font_size - 2)}px; "
            f"margin-top:28px; text-align:center;'>"
            "Presiona <b>Iniciar</b> para escuchar inglés desde tu micrófono.<br>"
            "La traducción al español aparecerá aquí en vivo."
            "</div>"
        )

    blocks: list[str] = []
    orig_size = max(11, font_size - 5)
    meta_size = max(10, font_size - 6)
    last_idx = len(segments) - 1

    for idx, seg in enumerate(segments):
        es_safe = html.escape(seg.translated_es)
        en_safe = html.escape(seg.original_en)
        ts_safe = html.escape(seg.timestamp)

        orig_html = ""
        if show_original and en_safe:
            meta = f"{ts_safe} · " if ts_safe else ""
            orig_html = (
                f"<div style='color:{palette.muted}; font-size:{orig_size}px; "
                f"margin-top:3px;'>"
                f"<span style='font-size:{meta_size}px;'>{meta}</span>{en_safe}"
                "</div>"
            )
        elif ts_safe:
            orig_html = (
                f"<div style='color:{palette.muted}; font-size:{meta_size}px; "
                f"margin-top:2px;'>{ts_safe}</div>"
            )

        is_latest = idx == last_idx
        border_left = (
            f"border-left:3px solid {palette.accent}; padding-left:10px; "
            if is_latest
            else ""
        )
        blocks.append(
            f"<div style='margin-bottom:14px; padding-bottom:10px; {border_left}"
            f"border-bottom:1px solid {palette.border};'>"
            f"<div style='color:{palette.foreground}; font-size:{font_size}px; "
            f"line-height:1.45;'>{es_safe}</div>"
            f"{orig_html}"
            "</div>"
        )

    return "".join(blocks)


class EngineSignals(QObject):
    """Puente thread-safe entre los hilos de audio/IA y la ventana Qt."""

    segment_ready = Signal(object)
    status_changed = Signal(str)
    level_changed = Signal(float, bool)
    error_occurred = Signal(str)
    running_changed = Signal(bool)


class MainWindow(QMainWindow):
    """Ventana principal de TraduccionViva."""

    def __init__(
        self,
        config: AppConfig,
        engine_factory=None,
        palette: ThemePalette | None = None,
    ) -> None:
        super().__init__()
        self._cfg = config
        self._palette = palette or load_omarchy_palette()
        self._segments: list[TranslatedSegment] = []
        self._pin_to_bottom: bool = True
        self._signals = EngineSignals(self)

        self._signals.segment_ready.connect(self._on_segment)
        self._signals.status_changed.connect(self._on_status)
        self._signals.level_changed.connect(self._on_level)
        self._signals.error_occurred.connect(self._on_error)
        self._signals.running_changed.connect(self._on_running_changed)

        factory = engine_factory or LiveTranslationEngine
        self._engine: LiveTranslationEngine = factory(
            config=self._cfg,
            on_segment=self._signals.segment_ready.emit,
            on_status=self._signals.status_changed.emit,
            on_level=self._signals.level_changed.emit,
            on_error=self._signals.error_occurred.emit,
            on_running_changed=self._signals.running_changed.emit,
        )

        self.setWindowTitle("TraduccionViva — Inglés → Español en vivo")
        self.resize(860, 560)
        self.setMinimumSize(620, 380)

        self._build_ui()
        self._apply_styles()
        self._populate_devices()
        self._render_view(force_scroll=False)
        self._setup_shortcuts()

    @property
    def segments(self) -> list[TranslatedSegment]:
        return self._segments

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Barra superior: Iniciar/Pausar + Micrófono + Nivel de voz
        top_bar = QHBoxLayout()
        top_bar.setSpacing(10)

        self.toggle_btn = QPushButton("▶  Iniciar")
        self.toggle_btn.setObjectName("primaryButton")
        self.toggle_btn.setMinimumWidth(130)
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.clicked.connect(self._toggle_listening)
        top_bar.addWidget(self.toggle_btn)

        mic_label = QLabel("Micrófono:")
        mic_label.setObjectName("mutedLabel")
        top_bar.addWidget(mic_label)

        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(220)
        self.device_combo.currentIndexChanged.connect(self._on_device_selected)
        top_bar.addWidget(self.device_combo, stretch=1)

        self.refresh_mic_btn = QPushButton("↻")
        self.refresh_mic_btn.setToolTip("Actualizar lista de micrófonos")
        self.refresh_mic_btn.setFixedWidth(34)
        self.refresh_mic_btn.clicked.connect(self._populate_devices)
        top_bar.addWidget(self.refresh_mic_btn)

        self.level_bar = QProgressBar()
        self.level_bar.setRange(0, 100)
        self.level_bar.setValue(0)
        self.level_bar.setTextVisible(False)
        self.level_bar.setFixedSize(110, 12)
        self.level_bar.setToolTip("Nivel del micrófono")
        top_bar.addWidget(self.level_bar)

        self.voice_indicator = QLabel("○ Silencio")
        self.voice_indicator.setObjectName("mutedLabel")
        self.voice_indicator.setFixedWidth(74)
        top_bar.addWidget(self.voice_indicator)

        root.addLayout(top_bar)

        # Barra de sensibilidad del micrófono en vivo
        sens_bar = QHBoxLayout()
        sens_bar.setSpacing(8)

        sens_title = QLabel("Sensibilidad:")
        sens_title.setObjectName("mutedLabel")
        sens_bar.addWidget(sens_title)

        self.sensitivity_slider = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity_slider.setRange(1, 10)
        self.sensitivity_slider.setValue(self._cfg.sensitivity)
        self.sensitivity_slider.setFixedWidth(160)
        self.sensitivity_slider.setToolTip(
            "Sube la sensibilidad si la plática se escucha baja o lejos del micrófono"
        )
        self.sensitivity_slider.valueChanged.connect(self._on_sensitivity_changed)
        sens_bar.addWidget(self.sensitivity_slider)

        self.sensitivity_value = QLabel(f"{self._cfg.sensitivity}/10")
        self.sensitivity_value.setObjectName("mutedLabel")
        self.sensitivity_value.setFixedWidth(36)
        sens_bar.addWidget(self.sensitivity_value)

        sens_hint = QLabel("Si no marca ● Voz verde al hablar, sube la sensibilidad")
        sens_hint.setObjectName("mutedLabel")
        sens_bar.addWidget(sens_hint, stretch=1)

        root.addLayout(sens_bar)

        # Área principal de traducción en vivo
        self.transcript_view = QTextBrowser()
        self.transcript_view.setOpenExternalLinks(False)
        self.transcript_view.setReadOnly(True)
        self.transcript_view.verticalScrollBar().rangeChanged.connect(self._on_scroll_range_changed)
        root.addWidget(self.transcript_view, stretch=1)

        # Barra inferior: Estado + Opciones de vista + Limpiar + Guardar
        bottom_bar = QHBoxLayout()
        bottom_bar.setSpacing(10)

        self.status_label = QLabel("Listo — presiona Iniciar para escuchar")
        self.status_label.setObjectName("statusLabel")
        bottom_bar.addWidget(self.status_label, stretch=1)

        self.show_en_checkbox = QCheckBox("Mostrar inglés")
        self.show_en_checkbox.setChecked(self._cfg.show_original_text)
        self.show_en_checkbox.toggled.connect(self._on_toggle_original)
        bottom_bar.addWidget(self.show_en_checkbox)

        self.font_down_btn = QPushButton("A−")
        self.font_down_btn.setToolTip("Reducir tamaño de texto")
        self.font_down_btn.setFixedWidth(38)
        self.font_down_btn.clicked.connect(lambda: self._adjust_font(-2))
        bottom_bar.addWidget(self.font_down_btn)

        self.font_up_btn = QPushButton("A+")
        self.font_up_btn.setToolTip("Aumentar tamaño de texto")
        self.font_up_btn.setFixedWidth(38)
        self.font_up_btn.clicked.connect(lambda: self._adjust_font(2))
        bottom_bar.addWidget(self.font_up_btn)

        self.clear_btn = QPushButton("Limpiar")
        self.clear_btn.clicked.connect(self._clear_transcript)
        bottom_bar.addWidget(self.clear_btn)

        self.save_btn = QPushButton("Guardar .txt")
        self.save_btn.clicked.connect(self._save_transcript)
        bottom_bar.addWidget(self.save_btn)

        root.addLayout(bottom_bar)

    def _apply_styles(self) -> None:
        p = self._palette
        self.setStyleSheet(
            f"""
            QMainWindow, QWidget {{
                background-color: {p.background};
                color: {p.foreground};
                font-family: "Segoe UI", "Inter", "Noto Sans", sans-serif;
                font-size: 13px;
            }}
            QTextBrowser {{
                background-color: {p.surface};
                color: {p.foreground};
                border: 1px solid {p.border};
                border-radius: 8px;
                padding: 14px;
            }}
            QPushButton {{
                background-color: {p.surface};
                color: {p.foreground};
                border: 1px solid {p.border};
                border-radius: 6px;
                padding: 7px 12px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                border-color: {p.accent};
            }}
            QPushButton#primaryButton {{
                background-color: {p.accent};
                color: {p.accent_fg};
                border: 1px solid {p.accent};
                padding: 8px 16px;
                font-size: 14px;
            }}
            QPushButton#primaryButton[active="true"] {{
                background-color: {p.danger};
                color: #ffffff;
                border-color: {p.danger};
            }}
            QComboBox {{
                background-color: {p.surface};
                color: {p.foreground};
                border: 1px solid {p.border};
                border-radius: 6px;
                padding: 6px 10px;
            }}
            QProgressBar {{
                background-color: {p.surface};
                border: 1px solid {p.border};
                border-radius: 6px;
            }}
            QProgressBar::chunk {{
                background-color: {p.accent};
                border-radius: 5px;
            }}
            QLabel#mutedLabel, QLabel#statusLabel {{
                color: {p.muted};
            }}
            QCheckBox {{
                spacing: 6px;
                color: {p.foreground};
            }}
            """
        )

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=self._toggle_listening)
        QShortcut(QKeySequence("Ctrl+L"), self, activated=self._clear_transcript)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_transcript)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)

    def _populate_devices(self) -> None:
        current_target = self._cfg.input_device
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        self.device_combo.addItem("Micrófono predeterminado del sistema", None)
        selected_idx = 0
        for idx, dev in enumerate(list_input_devices(), start=1):
            self.device_combo.addItem(dev.description, dev.node_name)
            if current_target and dev.node_name == current_target:
                selected_idx = idx
        self.device_combo.setCurrentIndex(selected_idx)
        self.device_combo.blockSignals(False)

    def _on_device_selected(self, index: int) -> None:
        node_name = self.device_combo.itemData(index)
        self._engine.set_input_device(node_name)

    def _on_sensitivity_changed(self, value: int) -> None:
        self.sensitivity_value.setText(f"{value}/10")
        self._engine.set_sensitivity(value)

    def _toggle_listening(self) -> None:
        if self._engine.is_running or self._engine.is_starting:
            self._engine.pause()
            self._set_button_active(False)
        else:
            self.toggle_btn.setText("⏳  Iniciando...")
            self._engine.start()

    def _set_button_active(self, active: bool) -> None:
        self.toggle_btn.setProperty("active", active)
        self.toggle_btn.setText("⏸  Pausar" if active else "▶  Iniciar")
        self.toggle_btn.style().unpolish(self.toggle_btn)
        self.toggle_btn.style().polish(self.toggle_btn)

    def _on_running_changed(self, running: bool) -> None:
        self._set_button_active(running)
        if not running:
            self.level_bar.setValue(0)
            self._set_voice_indicator(False)

    def _on_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _set_voice_indicator(self, is_speaking: bool) -> None:
        if is_speaking:
            self.voice_indicator.setText("● Voz")
            self.voice_indicator.setStyleSheet(
                f"color: {self._palette.success}; font-weight: 700;"
            )
        else:
            self.voice_indicator.setText("○ Silencio")
            self.voice_indicator.setStyleSheet(f"color: {self._palette.muted};")

    def _on_level(self, level: float, is_speaking: bool) -> None:
        pct = max(0, min(100, int(level * 100)))
        self.level_bar.setValue(pct)
        self._set_voice_indicator(is_speaking)
        chunk_color = self._palette.success if is_speaking else self._palette.accent
        self.level_bar.setStyleSheet(
            f"QProgressBar {{ background-color: {self._palette.surface}; "
            f"border: 1px solid {self._palette.border}; border-radius: 6px; }}"
            f"QProgressBar::chunk {{ background-color: {chunk_color}; border-radius: 5px; }}"
        )

    def _on_error(self, message: str) -> None:
        self.status_label.setText(f"Error: {message}")
        self._set_button_active(False)

    def _on_segment(self, segment: TranslatedSegment) -> None:
        self._segments.append(segment)
        self._render_view(force_scroll=True)

    def _on_toggle_original(self, checked: bool) -> None:
        self._cfg.show_original_text = checked
        self._render_view(force_scroll=True)

    def _adjust_font(self, delta: int) -> None:
        self._cfg.font_size = max(12, min(36, self._cfg.font_size + delta))
        self._render_view(force_scroll=True)

    def _clear_transcript(self) -> None:
        self._segments.clear()
        self._render_view(force_scroll=True)

    def _save_transcript(self) -> None:
        if not self._segments:
            self.status_label.setText("No hay texto para guardar todavía.")
            return

        default_name = f"traduccionviva-{time.strftime('%Y%m%d-%H%M%S')}.txt"
        default_path = str(Path.home() / "Documents" / default_name)
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Guardar transcripción",
            default_path,
            "Archivos de texto (*.txt);;Todos los archivos (*)",
        )
        if not file_path:
            return

        content = format_transcript_plain(
            self._segments,
            include_original=self._cfg.show_original_text,
        )
        try:
            Path(file_path).write_text(content, encoding="utf-8")
            self.status_label.setText(f"Transcripción guardada en {Path(file_path).name}")
        except OSError as exc:
            QMessageBox.warning(self, "Error al guardar", f"No se pudo guardar el archivo:\n{exc}")

    def _on_scroll_range_changed(self, _minimum: int, maximum: int) -> None:
        if self._pin_to_bottom:
            self.transcript_view.verticalScrollBar().setValue(maximum)

    def _scroll_to_bottom(self) -> None:
        self.transcript_view.moveCursor(QTextCursor.MoveOperation.End)
        self.transcript_view.ensureCursorVisible()
        sb = self.transcript_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _render_view(self, force_scroll: bool) -> None:
        self._pin_to_bottom = force_scroll
        sb = self.transcript_view.verticalScrollBar()
        prev_pos = sb.value()
        html_doc = render_segments_html(
            self._segments,
            palette=self._palette,
            font_size=self._cfg.font_size,
            show_original=self._cfg.show_original_text,
        )
        self.transcript_view.setHtml(html_doc)
        if force_scroll:
            self._scroll_to_bottom()
            QTimer.singleShot(0, self._scroll_to_bottom)
        else:
            sb.setValue(min(prev_pos, sb.maximum()))

    def closeEvent(self, event: QCloseEvent) -> None:
        self._engine.shutdown()
        super().closeEvent(event)


def launch_ui(config: AppConfig | None = None) -> int:
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(sys.argv)
        app.setApplicationName("TraduccionViva")
        app.setDesktopFileName("traduccionviva")

    window = MainWindow(config or AppConfig())
    window.show()
    if owns_app:
        return app.exec()
    return 0

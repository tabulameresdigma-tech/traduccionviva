import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from traduccionviva.config import AppConfig
from traduccionviva.pipeline import TranslatedSegment
from traduccionviva.ui import (
    MainWindow,
    ThemePalette,
    format_transcript_plain,
    load_omarchy_palette,
    render_segments_html,
)


class _FakeEngine:
    def __init__(
        self,
        config: AppConfig,
        on_segment,
        on_status=None,
        on_level=None,
        on_error=None,
        on_running_changed=None,
    ) -> None:
        self.config = config
        self.on_segment = on_segment
        self.on_status = on_status
        self.on_level = on_level
        self.on_error = on_error
        self.on_running_changed = on_running_changed
        self.is_running = False
        self.is_starting = False
        self.shutdown_called = False

    def start(self) -> None:
        self.is_running = True
        if self.on_running_changed:
            self.on_running_changed(True)
        if self.on_status:
            self.on_status("Escuchando (fake)...")

    def pause(self) -> None:
        self.is_running = False
        if self.on_running_changed:
            self.on_running_changed(False)
        if self.on_status:
            self.on_status("Pausado")

    def set_input_device(self, node_name: str | None) -> None:
        self.config.input_device = node_name

    def set_sensitivity(self, sensitivity: int) -> None:
        self.config.sensitivity = sensitivity

    def set_whisper_model(self, model_id: str) -> None:
        self.config.whisper_model = model_id

    def set_glossary_settings(
        self,
        glossary_text: str,
        correction_rules_text: str,
        phonetic_enabled: bool,
        use_rolling_context: bool,
    ) -> None:
        self.config.glossary_text = glossary_text
        self.config.correction_rules_text = correction_rules_text
        self.config.phonetic_correction_enabled = phonetic_enabled
        self.config.use_rolling_context = use_rolling_context

    def reset_context(self) -> None:
        pass

    def shutdown(self) -> None:
        self.pause()
        self.shutdown_called = True


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_load_omarchy_palette_parses_colors_toml(tmp_path: Path) -> None:
    colors_file = tmp_path / "colors.toml"
    colors_file.write_text(
        'background = "#101218"\nforeground = "#f0f4f8"\naccent = "#00b4d8"\n',
        encoding="utf-8",
    )
    pal = load_omarchy_palette(colors_file)
    assert pal.background == "#101218"
    assert pal.foreground == "#f0f4f8"
    assert pal.accent == "#00b4d8"


def test_format_and_render_segments() -> None:
    segs = [
        TranslatedSegment(
            original_en="Hello <world>",
            translated_es="Hola <mundo>",
            timestamp="09:30:00",
            corrections=("vebhook → webhook",),
        )
    ]
    plain = format_transcript_plain(segs, include_original=True)
    assert "[09:30:00] Hola <mundo>" in plain
    assert "EN: Hello <world>" in plain

    rendered = render_segments_html(segs, ThemePalette(), font_size=18, show_original=True)
    assert "Hola &lt;mundo&gt;" in rendered
    assert "Hello &lt;world&gt;" in rendered
    assert "corregido: vebhook → webhook" in rendered


def test_main_window_lifecycle_offscreen() -> None:
    app = _get_app()
    created_engines: list[_FakeEngine] = []

    def factory(**kwargs) -> _FakeEngine:
        eng = _FakeEngine(**kwargs)
        created_engines.append(eng)
        return eng

    win = MainWindow(AppConfig(), engine_factory=factory, palette=ThemePalette())
    eng = created_engines[0]

    # Iniciar y recibir un segmento traducido
    win.toggle_btn.click()
    app.processEvents()
    assert eng.is_running
    assert "Pausar" in win.toggle_btn.text()

    eng.on_segment(
        TranslatedSegment(
            original_en="Good morning everyone.",
            translated_es="Buenos días a todos.",
            timestamp="09:35:00",
        )
    )
    app.processEvents()
    assert len(win.segments) == 1
    assert "Buenos días a todos." in win.transcript_view.toPlainText()
    assert "Good morning everyone." in win.transcript_view.toPlainText()

    # Ocultar texto original en inglés
    win.show_en_checkbox.setChecked(False)
    app.processEvents()
    assert "Buenos días a todos." in win.transcript_view.toPlainText()
    assert "Good morning everyone." not in win.transcript_view.toPlainText()

    # Sensibilidad en vivo
    win.sensitivity_slider.setValue(9)
    app.processEvents()
    assert eng.config.sensitivity == 9
    assert win.sensitivity_value.text() == "9/10"

    # Selector de modelo Whisper y panel de glosario/acentos
    win.model_combo.setCurrentIndex(0)
    app.processEvents()
    assert eng.config.whisper_model == win.model_combo.itemData(0)

    assert win.glossary_panel.isHidden()
    win.glossary_toggle_btn.setChecked(True)
    app.processEvents()
    assert not win.glossary_panel.isHidden()

    win.glossary_edit.setPlainText("Kubernetes, Jira, webhook")
    win.rules_edit.setPlainText("jayra -> Jira")
    win.apply_glossary_btn.click()
    app.processEvents()
    assert eng.config.glossary_text == "Kubernetes, Jira, webhook"
    assert eng.config.correction_rules_text == "jayra -> Jira"
    assert "3 término(s)" in win.status_label.text()

    # Al acumularse muchos mensajes, el scroll siempre se mantiene abajo en los más recientes
    win.show()
    app.processEvents()
    for i in range(25):
        eng.on_segment(
            TranslatedSegment(
                original_en=f"English line number {i} from the live talk.",
                translated_es=f"Línea traducida número {i} de la plática en vivo.",
                timestamp=f"09:35:{i:02d}",
            )
        )
        app.processEvents()
    sb = win.transcript_view.verticalScrollBar()
    assert sb.maximum() > 0
    assert sb.value() == sb.maximum()

    # Pausar y cerrar libera el motor
    win.toggle_btn.click()
    app.processEvents()
    assert not eng.is_running

    win.close()
    app.processEvents()
    assert eng.shutdown_called

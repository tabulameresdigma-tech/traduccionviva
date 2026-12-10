from traduccionviva import __version__
from traduccionviva.config import AppConfig


def test_version_defined() -> None:
    assert __version__ == "0.1.0"


def test_default_config_languages() -> None:
    cfg = AppConfig()
    assert cfg.source_language == "en"
    assert cfg.target_language == "es"
    assert cfg.sample_rate == 16_000

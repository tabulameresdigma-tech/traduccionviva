"""Punto de entrada CLI / escritorio para TraduccionViva."""

from __future__ import annotations

import os
import sys

from traduccionviva.config import AppConfig
from traduccionviva.ui import launch_ui


def _ensure_windowed_stdio() -> None:
    """En ejecutables sin consola en Windows, stdout/stderr pueden ser None."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def main() -> int:
    _ensure_windowed_stdio()
    return launch_ui(AppConfig())


if __name__ == "__main__":
    raise SystemExit(main())

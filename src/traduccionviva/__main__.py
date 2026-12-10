"""Punto de entrada CLI / escritorio para TraduccionViva."""

from __future__ import annotations

from traduccionviva.config import AppConfig
from traduccionviva.ui import launch_ui


def main() -> int:
    return launch_ui(AppConfig())


if __name__ == "__main__":
    raise SystemExit(main())

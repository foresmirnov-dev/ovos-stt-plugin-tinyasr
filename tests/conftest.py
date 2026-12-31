"""Pytest fixtures isolating OVOS configuration away from the user's home directory."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_ovos_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent tests from reading or writing ~/.config/mycroft/mycroft.conf."""
    cfg_dir = tmp_path / "xdg_config"
    cfg_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_dir))

"""Build the application with in-memory hardware for integration tests."""

from pathlib import Path
from typing import Any

from tube_grabber.config import load_config


def offline_config(path: str | Path = "config/app.yaml") -> dict[str, Any]:
    config = load_config(path)
    config["runtime"]["mode"] = "fake"
    return config

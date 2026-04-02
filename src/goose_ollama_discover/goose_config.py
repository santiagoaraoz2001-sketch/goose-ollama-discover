"""Goose configuration integration — read/write ~/.config/goose/config.yaml."""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger(__name__)

_GOOSE_CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "goose"
_GOOSE_CONFIG_PATH = _GOOSE_CONFIG_DIR / "config.yaml"


class GooseConfig:
    """Read and modify the Goose config.yaml to manage model assignments."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _GOOSE_CONFIG_PATH
        self._raw: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            with open(self.path) as f:
                self._raw = yaml.safe_load(f) or {}
        else:
            self._raw = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            yaml.dump(self._raw, f, default_flow_style=False, sort_keys=False)

    # ── Readers ─────────────────────────────────────────────────────────────

    @property
    def current_provider(self) -> str:
        return self._raw.get("GOOSE_PROVIDER", "")

    @property
    def current_model(self) -> str:
        return self._raw.get("GOOSE_MODEL", "")

    @property
    def current_worker_provider(self) -> str:
        return self._raw.get("GOOSE_WORKER_PROVIDER", "")

    @property
    def current_worker_model(self) -> str:
        return self._raw.get("GOOSE_WORKER_MODEL", "")

    @property
    def ollama_host(self) -> str:
        return self._raw.get("OLLAMA_HOST", "localhost")

    def summary(self) -> dict[str, str]:
        """Return a summary of the current Goose model configuration."""
        return {
            "provider": self.current_provider,
            "model": self.current_model,
            "worker_provider": self.current_worker_provider,
            "worker_model": self.current_worker_model,
            "ollama_host": self.ollama_host,
            "config_path": str(self.path),
        }

    # ── Writers ─────────────────────────────────────────────────────────────

    def set_model(self, model: str, provider: str = "ollama") -> None:
        """Set the primary Goose model."""
        self._load()  # Re-read to avoid overwriting concurrent changes
        self._raw["GOOSE_PROVIDER"] = provider
        self._raw["GOOSE_MODEL"] = model
        self._save()
        log.info("Goose model set to %s (%s)", model, provider)

    def set_worker_model(self, model: str, provider: str = "ollama") -> None:
        """Set the Goose worker model."""
        self._load()
        self._raw["GOOSE_WORKER_PROVIDER"] = provider
        self._raw["GOOSE_WORKER_MODEL"] = model
        self._save()
        log.info("Goose worker model set to %s (%s)", model, provider)

    def set_ollama_host(self, host: str) -> None:
        """Update the Ollama host in Goose config."""
        self._load()
        self._raw["OLLAMA_HOST"] = host
        self._save()
        log.info("Ollama host set to %s", host)

    def ensure_ollama_provider(self) -> bool:
        """Ensure Ollama is configured as the provider. Returns True if changed."""
        self._load()
        changed = False
        if self._raw.get("GOOSE_PROVIDER") != "ollama":
            self._raw["GOOSE_PROVIDER"] = "ollama"
            changed = True
        if "OLLAMA_HOST" not in self._raw:
            self._raw["OLLAMA_HOST"] = "localhost"
            changed = True
        if "OLLAMA_TIMEOUT" not in self._raw:
            self._raw["OLLAMA_TIMEOUT"] = "600"
            changed = True
        if changed:
            self._save()
        return changed

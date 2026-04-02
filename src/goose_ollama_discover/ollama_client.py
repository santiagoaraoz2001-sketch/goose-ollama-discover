"""Ollama HTTP API client for model discovery and lifecycle management."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

import requests

log = logging.getLogger(__name__)

# Default Ollama host — respects OLLAMA_HOST env var same as the Ollama CLI.
_DEFAULT_HOST = "http://localhost:11434"


def _host() -> str:
    host = os.environ.get("OLLAMA_HOST", _DEFAULT_HOST).rstrip("/")
    if not host.startswith("http"):
        host = f"http://{host}"
    return host


# Rough parameter-count to VRAM mapping (Q4 quantisation assumed).
_SIZE_HINTS: dict[str, float] = {
    "0.5b": 0.5, "1b": 1.0, "1.5b": 1.2, "3b": 2.5, "4b": 3.0,
    "7b": 5.0, "8b": 5.5, "12b": 8.5, "13b": 9.0, "14b": 10.0,
    "22b": 14.0, "27b": 17.0, "32b": 20.0, "34b": 22.0,
    "70b": 42.0, "72b": 44.0, "110b": 65.0, "123b": 75.0,
    "228b": 140.0,
}


def estimate_vram_gb(model_name: str, size_bytes: int = 0) -> float:
    """Best-effort VRAM estimate from the model tag or file size."""
    lower = model_name.lower()
    for tag, gb in sorted(_SIZE_HINTS.items(), key=lambda x: -x[1]):
        if tag in lower:
            return gb
    # Fallback: file size ÷ ~1.1 (overhead) for loaded VRAM
    if size_bytes > 0:
        return round(size_bytes / (1024**3) * 1.1, 1)
    return 8.0  # conservative default


@dataclass
class OllamaModel:
    """Rich metadata for a single Ollama model."""
    name: str
    family: str = "unknown"
    parameter_size: str = ""
    quantization: str = ""
    format: str = ""
    size_bytes: int = 0
    size_gb: float = 0.0
    vram_estimate_gb: float = 0.0
    modified_at: str = ""
    digest: str = ""
    loaded: bool = False
    families: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "family": self.family,
            "parameter_size": self.parameter_size,
            "quantization": self.quantization,
            "format": self.format,
            "size_bytes": self.size_bytes,
            "size_gb": self.size_gb,
            "vram_estimate_gb": self.vram_estimate_gb,
            "modified_at": self.modified_at,
            "digest": self.digest,
            "loaded": self.loaded,
            "families": self.families,
        }


class OllamaClient:
    """Async-friendly client for the Ollama HTTP API."""

    def __init__(self, host: str | None = None) -> None:
        self.host = (host or _host()).rstrip("/")

    def _get(self, path: str, timeout: int = 15) -> dict:
        resp = requests.get(f"{self.host}{path}", timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, json: dict, timeout: int = 120) -> dict:
        resp = requests.post(f"{self.host}{path}", json=json, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

    # ── Discovery ───────────────────────────────────────────────────────────

    def discover_models(self) -> list[OllamaModel]:
        """Fetch all models from Ollama with rich metadata."""
        data = self._get("/api/tags")

        # Fetch running models to mark loaded state
        running: set[str] = set()
        try:
            ps_data = self._get("/api/ps")
            for m in ps_data.get("models", []):
                running.add(m.get("name", ""))
        except Exception:
            pass

        models: list[OllamaModel] = []
        for m in data.get("models", []):
            details = m.get("details", {})
            size_bytes = m.get("size", 0)
            name = m["name"]
            model = OllamaModel(
                name=name,
                family=details.get("family", "unknown"),
                parameter_size=details.get("parameter_size", ""),
                quantization=details.get("quantization_level", ""),
                format=details.get("format", ""),
                size_bytes=size_bytes,
                size_gb=round(size_bytes / (1024**3), 1),
                vram_estimate_gb=estimate_vram_gb(name, size_bytes),
                modified_at=m.get("modified_at", ""),
                digest=m.get("digest", ""),
                loaded=name in running,
                families=details.get("families", []),
            )
            models.append(model)

        return models

    def running_models(self) -> list[dict]:
        """Return currently loaded/running models with their resource usage."""
        data = self._get("/api/ps")
        return data.get("models", [])

    # ── Lifecycle ───────────────────────────────────────────────────────────

    def load_model(self, model: str) -> None:
        """Load a model into VRAM (pin with keep_alive=-1)."""
        log.info("Loading %s into VRAM", model)
        self._post("/api/generate", {"model": model, "prompt": "", "keep_alive": -1}, timeout=300)
        log.info("Model %s loaded", model)

    def unload_model(self, model: str) -> None:
        """Evict a model from VRAM."""
        log.info("Unloading %s from VRAM", model)
        try:
            self._post("/api/generate", {"model": model, "prompt": "", "keep_alive": 0}, timeout=30)
        except Exception as e:
            log.warning("Failed to unload %s: %s", model, e)

    def pull_model(self, model: str) -> str:
        """Pull a model from the Ollama library. Returns status message."""
        log.info("Pulling %s from Ollama library", model)
        resp = requests.post(
            f"{self.host}/api/pull",
            json={"model": model, "stream": False},
            timeout=3600,
        )
        resp.raise_for_status()
        return resp.json().get("status", "success")

    def delete_model(self, model: str) -> None:
        """Delete a model from local storage."""
        log.info("Deleting %s", model)
        resp = requests.delete(f"{self.host}/api/delete", json={"model": model}, timeout=30)
        resp.raise_for_status()

    def show_model(self, model: str) -> dict:
        """Get detailed information about a specific model (modelfile, parameters, etc.)."""
        return self._post("/api/show", {"model": model}, timeout=30)

    # ── Health ──────────────────────────────────────────────────────────────

    def is_running(self) -> bool:
        """Check if the Ollama server is reachable."""
        try:
            requests.get(f"{self.host}/api/tags", timeout=5)
            return True
        except Exception:
            return False

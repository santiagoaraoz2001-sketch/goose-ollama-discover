"""Tests for the Goose config integration module."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import yaml

from goose_ollama_discover.goose_config import GooseConfig


@pytest.fixture
def tmp_config(tmp_path):
    """Create a temporary config file with default Goose settings."""
    config_path = tmp_path / "config.yaml"
    config_data = {
        "GOOSE_PROVIDER": "ollama",
        "GOOSE_MODEL": "nemotron-3-super:latest",
        "GOOSE_WORKER_PROVIDER": "ollama",
        "GOOSE_WORKER_MODEL": "devstral-small-2",
        "OLLAMA_HOST": "localhost",
        "OLLAMA_TIMEOUT": "600",
        "extensions": {},
    }
    with open(config_path, "w") as f:
        yaml.dump(config_data, f)
    return config_path


class TestGooseConfig:
    def test_read_properties(self, tmp_config):
        cfg = GooseConfig(path=tmp_config)
        assert cfg.current_provider == "ollama"
        assert cfg.current_model == "nemotron-3-super:latest"
        assert cfg.current_worker_model == "devstral-small-2"
        assert cfg.ollama_host == "localhost"

    def test_set_model(self, tmp_config):
        cfg = GooseConfig(path=tmp_config)
        cfg.set_model("llama3:70b", provider="ollama")

        # Re-read to verify persistence
        cfg2 = GooseConfig(path=tmp_config)
        assert cfg2.current_model == "llama3:70b"
        assert cfg2.current_provider == "ollama"

    def test_set_worker_model(self, tmp_config):
        cfg = GooseConfig(path=tmp_config)
        cfg.set_worker_model("qwen3:8b")

        cfg2 = GooseConfig(path=tmp_config)
        assert cfg2.current_worker_model == "qwen3:8b"

    def test_preserves_other_fields(self, tmp_config):
        cfg = GooseConfig(path=tmp_config)
        cfg.set_model("new-model:latest")

        # Read raw YAML to ensure extensions weren't lost
        with open(tmp_config) as f:
            raw = yaml.safe_load(f)
        assert "extensions" in raw
        assert raw["OLLAMA_TIMEOUT"] == "600"

    def test_summary(self, tmp_config):
        cfg = GooseConfig(path=tmp_config)
        s = cfg.summary()
        assert s["provider"] == "ollama"
        assert s["model"] == "nemotron-3-super:latest"
        assert "config_path" in s

    def test_ensure_ollama_provider_noop(self, tmp_config):
        cfg = GooseConfig(path=tmp_config)
        changed = cfg.ensure_ollama_provider()
        assert changed is False  # Already configured

    def test_ensure_ollama_provider_sets_missing(self, tmp_path):
        config_path = tmp_path / "config.yaml"
        with open(config_path, "w") as f:
            yaml.dump({"GOOSE_PROVIDER": "openai", "GOOSE_MODEL": "gpt-4"}, f)

        cfg = GooseConfig(path=config_path)
        changed = cfg.ensure_ollama_provider()
        assert changed is True
        assert cfg.current_provider == "ollama"

    def test_missing_config_file(self, tmp_path):
        config_path = tmp_path / "nonexistent" / "config.yaml"
        cfg = GooseConfig(path=config_path)
        assert cfg.current_model == ""
        assert cfg.current_provider == ""

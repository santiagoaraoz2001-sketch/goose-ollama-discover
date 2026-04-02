"""Tests for the Ollama client module."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from goose_ollama_discover.ollama_client import OllamaClient, OllamaModel, estimate_vram_gb


class TestEstimateVram:
    def test_known_sizes(self):
        assert estimate_vram_gb("llama3:7b") == 5.0
        assert estimate_vram_gb("qwen3:70b") == 42.0
        assert estimate_vram_gb("phi4-mini:3b") == 2.5

    def test_case_insensitive(self):
        assert estimate_vram_gb("Llama3:7B-instruct") == 5.0

    def test_fallback_from_file_size(self):
        # 10 GB file → ~11 GB VRAM estimate
        result = estimate_vram_gb("unknown-model", size_bytes=10 * 1024**3)
        assert result == pytest.approx(11.0, abs=0.5)

    def test_default_when_unknown(self):
        assert estimate_vram_gb("totally-custom-model") == 8.0


class TestOllamaClient:
    def setup_method(self):
        self.client = OllamaClient(host="http://localhost:11434")

    @patch("goose_ollama_discover.ollama_client.requests.get")
    def test_is_running_true(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        assert self.client.is_running() is True

    @patch("goose_ollama_discover.ollama_client.requests.get")
    def test_is_running_false(self, mock_get):
        mock_get.side_effect = ConnectionError("refused")
        assert self.client.is_running() is False

    @patch.object(OllamaClient, "_get")
    def test_discover_models(self, mock_get):
        mock_get.side_effect = [
            {
                "models": [
                    {
                        "name": "llama3:8b",
                        "size": 5_000_000_000,
                        "modified_at": "2026-03-01T10:00:00Z",
                        "digest": "abc123",
                        "details": {
                            "family": "llama",
                            "parameter_size": "8B",
                            "quantization_level": "Q4_K_M",
                            "format": "gguf",
                            "families": ["llama"],
                        },
                    }
                ]
            },
            {"models": []},  # /api/ps
        ]

        models = self.client.discover_models()
        assert len(models) == 1
        m = models[0]
        assert m.name == "llama3:8b"
        assert m.family == "llama"
        assert m.parameter_size == "8B"
        assert m.quantization == "Q4_K_M"
        assert m.loaded is False
        assert m.size_gb == pytest.approx(4.7, abs=0.1)

    @patch.object(OllamaClient, "_get")
    def test_discover_marks_loaded(self, mock_get):
        mock_get.side_effect = [
            {
                "models": [
                    {
                        "name": "qwen3:14b",
                        "size": 10_000_000_000,
                        "details": {"family": "qwen3"},
                    }
                ]
            },
            {"models": [{"name": "qwen3:14b"}]},  # running
        ]

        models = self.client.discover_models()
        assert models[0].loaded is True


class TestOllamaModel:
    def test_to_dict(self):
        m = OllamaModel(
            name="test:7b",
            family="llama",
            parameter_size="7B",
            size_gb=5.0,
            vram_estimate_gb=5.0,
        )
        d = m.to_dict()
        assert d["name"] == "test:7b"
        assert d["family"] == "llama"
        assert d["size_gb"] == 5.0

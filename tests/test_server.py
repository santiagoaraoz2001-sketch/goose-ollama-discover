"""Tests for the MCP server tools."""

from __future__ import annotations

from unittest.mock import MagicMock, patch, AsyncMock

import pytest

from goose_ollama_discover.ollama_client import OllamaClient, OllamaModel
from goose_ollama_discover.goose_config import GooseConfig
from goose_ollama_discover import server


def _mock_models() -> list[OllamaModel]:
    return [
        OllamaModel(
            name="llama3:8b", family="llama", parameter_size="8B",
            quantization="Q4_K_M", size_gb=5.0, vram_estimate_gb=5.5, loaded=True,
        ),
        OllamaModel(
            name="qwen3:14b", family="qwen3", parameter_size="14B",
            quantization="Q4_K_M", size_gb=9.0, vram_estimate_gb=10.0, loaded=False,
        ),
        OllamaModel(
            name="nemotron-3-super:latest", family="nemotron_h_moe",
            parameter_size="123.6B", quantization="Q4_K_M",
            size_gb=81.0, vram_estimate_gb=75.0, loaded=False,
        ),
    ]


class TestListModels:
    @pytest.mark.asyncio
    @patch.object(OllamaClient, "is_running", return_value=True)
    @patch.object(OllamaClient, "discover_models", return_value=_mock_models())
    @patch("goose_ollama_discover.server.GooseConfig")
    @patch("goose_ollama_discover.server._client")
    async def test_lists_all(self, mock_client_fn, mock_cfg_cls, mock_discover, mock_running):
        mock_client = MagicMock()
        mock_client.is_running.return_value = True
        mock_client.discover_models.return_value = _mock_models()
        mock_client_fn.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.current_model = "nemotron-3-super:latest"
        mock_cfg.current_worker_model = "llama3:8b"
        mock_cfg_cls.return_value = mock_cfg

        result = await server.list_models()
        assert "3 available" in result
        assert "llama3:8b" in result
        assert "qwen3:14b" in result
        assert "nemotron-3-super:latest" in result

    @pytest.mark.asyncio
    @patch("goose_ollama_discover.server._client")
    async def test_offline(self, mock_client_fn):
        mock_client = MagicMock()
        mock_client.is_running.return_value = False
        mock_client_fn.return_value = mock_client

        result = await server.list_models()
        assert "not running" in result


class TestSearchModels:
    @pytest.mark.asyncio
    @patch("goose_ollama_discover.server._client")
    @patch("goose_ollama_discover.server.GooseConfig")
    async def test_search_by_family(self, mock_cfg_cls, mock_client_fn):
        mock_client = MagicMock()
        mock_client.is_running.return_value = True
        mock_client.discover_models.return_value = _mock_models()
        mock_client_fn.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.current_model = ""
        mock_cfg_cls.return_value = mock_cfg

        result = await server.search_models("llama")
        assert "1 matches" in result
        assert "llama3:8b" in result

    @pytest.mark.asyncio
    @patch("goose_ollama_discover.server._client")
    @patch("goose_ollama_discover.server.GooseConfig")
    async def test_no_matches(self, mock_cfg_cls, mock_client_fn):
        mock_client = MagicMock()
        mock_client.is_running.return_value = True
        mock_client.discover_models.return_value = _mock_models()
        mock_client_fn.return_value = mock_client

        result = await server.search_models("nonexistent")
        assert "No models matching" in result


class TestSwitchModel:
    @pytest.mark.asyncio
    @patch("goose_ollama_discover.server._client")
    @patch("goose_ollama_discover.server.GooseConfig")
    async def test_switch_existing(self, mock_cfg_cls, mock_client_fn):
        mock_client = MagicMock()
        mock_client.is_running.return_value = True
        mock_client.discover_models.return_value = _mock_models()
        mock_client_fn.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.current_model = "nemotron-3-super:latest"
        mock_cfg.path = "/tmp/config.yaml"
        mock_cfg_cls.return_value = mock_cfg

        result = await server.switch_model("qwen3:14b")
        assert "switched" in result
        mock_cfg.set_model.assert_called_once_with("qwen3:14b", provider="ollama")

    @pytest.mark.asyncio
    @patch("goose_ollama_discover.server._client")
    @patch("goose_ollama_discover.server.GooseConfig")
    async def test_switch_not_found(self, mock_cfg_cls, mock_client_fn):
        mock_client = MagicMock()
        mock_client.is_running.return_value = True
        mock_client.discover_models.return_value = _mock_models()
        mock_client_fn.return_value = mock_client

        result = await server.switch_model("nonexistent-model")
        assert "not installed" in result

    @pytest.mark.asyncio
    @patch("goose_ollama_discover.server._client")
    @patch("goose_ollama_discover.server.GooseConfig")
    async def test_switch_partial_match(self, mock_cfg_cls, mock_client_fn):
        mock_client = MagicMock()
        mock_client.is_running.return_value = True
        mock_client.discover_models.return_value = _mock_models()
        mock_client_fn.return_value = mock_client

        mock_cfg = MagicMock()
        mock_cfg.current_model = "old"
        mock_cfg.path = "/tmp/config.yaml"
        mock_cfg_cls.return_value = mock_cfg

        # "llama" matches only "llama3:8b" → auto-resolves
        result = await server.switch_model("llama")
        mock_cfg.set_model.assert_called_once_with("llama3:8b", provider="ollama")

"""Goose Ollama Discover — MCP extension for auto-discovering and managing local Ollama models."""

from goose_ollama_discover.server import mcp


def main() -> None:
    """CLI entry point for the MCP server."""
    mcp.run()

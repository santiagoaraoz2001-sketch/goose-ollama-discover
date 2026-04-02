"""MCP server — exposes Ollama model discovery and management tools to Goose.

Gives Goose full visibility into locally available Ollama models and the ability
to switch between them without manual config editing.
"""

from __future__ import annotations

import logging

from mcp.server.fastmcp import FastMCP

from goose_ollama_discover.ollama_client import OllamaClient
from goose_ollama_discover.goose_config import GooseConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

mcp = FastMCP("goose-ollama-discover")


def _client() -> OllamaClient:
    cfg = GooseConfig()
    host = cfg.ollama_host
    if host and not host.startswith("http"):
        host = f"http://{host}:11434"
    return OllamaClient(host)


# =============================================================================
# Discovery tools
# =============================================================================

@mcp.tool()
async def list_models() -> str:
    """List all locally available Ollama models with metadata.

    Returns a formatted table of every model installed in Ollama, including:
    name, family, parameter count, quantization level, disk size, estimated
    VRAM usage, and whether the model is currently loaded in memory.

    Use this to see what models are available before switching.
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running. Start it with `ollama serve` or launch the Ollama app."

    models = client.discover_models()
    if not models:
        return "No models found. Pull one with: `ollama pull <model>`"

    cfg = GooseConfig()
    current = cfg.current_model
    worker = cfg.current_worker_model

    lines: list[str] = []
    lines.append(f"## Ollama Models ({len(models)} available)\n")
    lines.append(f"**Current Goose model**: `{current}` | **Worker**: `{worker}`\n")

    # Group by family
    families: dict[str, list] = {}
    for m in models:
        families.setdefault(m.family, []).append(m)

    for family in sorted(families.keys()):
        fam_models = families[family]
        lines.append(f"\n### {family}")
        lines.append("| Model | Params | Quant | Disk | VRAM Est. | Status |")
        lines.append("|-------|--------|-------|------|-----------|--------|")

        for m in sorted(fam_models, key=lambda x: -x.size_bytes):
            status_parts: list[str] = []
            if m.loaded:
                status_parts.append("loaded")
            if m.name == current:
                status_parts.append("**active**")
            if m.name == worker:
                status_parts.append("worker")
            status = ", ".join(status_parts) if status_parts else "-"

            quant = m.quantization if m.quantization != "unknown" else "-"
            lines.append(
                f"| `{m.name}` | {m.parameter_size or '-'} | {quant} "
                f"| {m.size_gb} GB | ~{m.vram_estimate_gb} GB | {status} |"
            )

    return "\n".join(lines)


@mcp.tool()
async def search_models(query: str) -> str:
    """Search installed Ollama models by name, family, or parameter size.

    Args:
        query: Search term (matches against model name, family, parameter size,
               and quantization level). Case-insensitive.
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    models = client.discover_models()
    q = query.lower()
    matches = [
        m for m in models
        if q in m.name.lower()
        or q in m.family.lower()
        or q in m.parameter_size.lower()
        or q in m.quantization.lower()
        or q in " ".join(m.families).lower()
    ]

    if not matches:
        return f"No models matching '{query}'."

    cfg = GooseConfig()
    current = cfg.current_model

    lines = [f"## Search Results for '{query}' ({len(matches)} matches)\n"]
    for m in matches:
        active = " **(active)**" if m.name == current else ""
        loaded = " [loaded]" if m.loaded else ""
        lines.append(
            f"- `{m.name}` — {m.family}, {m.parameter_size or '?'}, "
            f"{m.quantization or '?'}, {m.size_gb} GB{active}{loaded}"
        )

    return "\n".join(lines)


@mcp.tool()
async def model_info(model: str) -> str:
    """Get detailed information about a specific Ollama model.

    Shows the full modelfile, template, parameters, and system prompt
    for a given model.

    Args:
        model: The exact model name (e.g. 'llama4-scout-17b:latest').
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    try:
        info = client.show_model(model)
    except Exception as e:
        return f"Failed to get info for '{model}': {e}"

    lines = [f"## Model Info: `{model}`\n"]

    if "modelfile" in info:
        lines.append("### Modelfile")
        # Truncate very long modelfiles
        mf = info["modelfile"]
        if len(mf) > 2000:
            mf = mf[:2000] + "\n... (truncated)"
        lines.append(f"```\n{mf}\n```")

    if "parameters" in info:
        lines.append("\n### Parameters")
        lines.append(f"```\n{info['parameters']}\n```")

    if "template" in info:
        lines.append("\n### Chat Template")
        tmpl = info["template"]
        if len(tmpl) > 1000:
            tmpl = tmpl[:1000] + "\n... (truncated)"
        lines.append(f"```\n{tmpl}\n```")

    details = info.get("details", {})
    if details:
        lines.append("\n### Details")
        for k, v in details.items():
            lines.append(f"- **{k}**: {v}")

    return "\n".join(lines)


# =============================================================================
# Model switching tools
# =============================================================================

@mcp.tool()
async def switch_model(model: str) -> str:
    """Switch the active Goose model to a different Ollama model.

    Updates ~/.config/goose/config.yaml to use the specified model.
    The change takes effect on the next Goose session (or after a provider refresh).

    Args:
        model: The Ollama model name to switch to (e.g. 'nemotron-3-super:latest').
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    # Verify model exists
    models = client.discover_models()
    names = {m.name for m in models}
    if model not in names:
        # Try partial match
        matches = [n for n in names if model.lower() in n.lower()]
        if len(matches) == 1:
            model = matches[0]
        elif matches:
            return (
                f"Model '{model}' not found. Did you mean one of:\n"
                + "\n".join(f"  - `{m}`" for m in sorted(matches))
            )
        else:
            return f"Model '{model}' is not installed. Pull it first with `ollama pull {model}`."

    cfg = GooseConfig()
    old_model = cfg.current_model
    cfg.set_model(model, provider="ollama")

    # Find model metadata for confirmation
    meta = next((m for m in models if m.name == model), None)
    info_parts = []
    if meta:
        if meta.parameter_size:
            info_parts.append(meta.parameter_size)
        if meta.family:
            info_parts.append(meta.family)
        if meta.quantization and meta.quantization != "unknown":
            info_parts.append(meta.quantization)

    info_str = f" ({', '.join(info_parts)})" if info_parts else ""

    return (
        f"Goose model switched: `{old_model}` -> `{model}`{info_str}\n\n"
        f"The change has been written to `{cfg.path}`. "
        f"Restart Goose or start a new session for the change to take effect."
    )


@mcp.tool()
async def switch_worker_model(model: str) -> str:
    """Switch the Goose worker model to a different Ollama model.

    The worker model handles simpler, routine tasks while the main model
    handles complex reasoning.

    Args:
        model: The Ollama model name for the worker role.
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    models = client.discover_models()
    names = {m.name for m in models}
    if model not in names:
        matches = [n for n in names if model.lower() in n.lower()]
        if len(matches) == 1:
            model = matches[0]
        elif matches:
            return (
                f"Model '{model}' not found. Did you mean:\n"
                + "\n".join(f"  - `{m}`" for m in sorted(matches))
            )
        else:
            return f"Model '{model}' is not installed."

    cfg = GooseConfig()
    old = cfg.current_worker_model
    cfg.set_worker_model(model, provider="ollama")

    return f"Goose worker model switched: `{old}` -> `{model}`"


# =============================================================================
# Lifecycle tools
# =============================================================================

@mcp.tool()
async def preload_model(model: str) -> str:
    """Load an Ollama model into VRAM so it's ready for instant inference.

    Useful for preloading a model you plan to switch to, avoiding cold-start
    latency.

    Args:
        model: The model name to load into VRAM.
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    try:
        client.load_model(model)
        return f"Model `{model}` loaded into VRAM and ready for inference."
    except Exception as e:
        return f"Failed to load `{model}`: {e}"


@mcp.tool()
async def unload_model(model: str) -> str:
    """Unload a model from VRAM to free memory.

    Args:
        model: The model name to evict from VRAM.
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    client.unload_model(model)
    return f"Model `{model}` unloaded from VRAM."


@mcp.tool()
async def running_models() -> str:
    """Show which models are currently loaded in VRAM.

    Returns a list of models that are actively loaded and consuming memory,
    along with their VRAM usage and idle time.
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    running = client.running_models()
    if not running:
        return "No models currently loaded in VRAM."

    lines = ["## Models Currently in VRAM\n"]
    for m in running:
        name = m.get("name", "unknown")
        size = m.get("size", 0)
        size_gb = round(size / (1024**3), 1) if size else 0
        vram = m.get("size_vram", 0)
        vram_gb = round(vram / (1024**3), 1) if vram else 0
        exp = m.get("expires_at", "")

        lines.append(f"- **`{name}`** — VRAM: {vram_gb} GB, Total: {size_gb} GB")
        if exp:
            lines.append(f"  Expires: {exp}")

    return "\n".join(lines)


# =============================================================================
# Status & configuration
# =============================================================================

@mcp.tool()
async def goose_model_status() -> str:
    """Show the current Goose model configuration and Ollama connection status.

    Displays which models Goose is configured to use, whether Ollama is
    reachable, and how many models are available locally.
    """
    cfg = GooseConfig()
    client = _client()

    lines = ["## Goose Model Status\n"]

    # Config
    summary = cfg.summary()
    lines.append("### Configuration")
    lines.append(f"- **Provider**: {summary['provider']}")
    lines.append(f"- **Model**: `{summary['model']}`")
    lines.append(f"- **Worker Provider**: {summary['worker_provider']}")
    lines.append(f"- **Worker Model**: `{summary['worker_model']}`")
    lines.append(f"- **Ollama Host**: {summary['ollama_host']}")
    lines.append(f"- **Config File**: `{summary['config_path']}`")
    lines.append("")

    # Ollama status
    lines.append("### Ollama Status")
    if client.is_running():
        models = client.discover_models()
        running = [m for m in models if m.loaded]
        total_disk = sum(m.size_gb for m in models)
        total_vram = sum(m.vram_estimate_gb for m in models if m.loaded)

        lines.append(f"- **Status**: Online")
        lines.append(f"- **Models Available**: {len(models)}")
        lines.append(f"- **Models Loaded**: {len(running)}")
        lines.append(f"- **Total Disk Usage**: {total_disk:.1f} GB")
        lines.append(f"- **Est. VRAM in Use**: {total_vram:.1f} GB")

        # Check if current model exists
        model_names = {m.name for m in models}
        if summary["model"] and summary["model"] not in model_names:
            lines.append(f"\n**Warning**: Active model `{summary['model']}` is not in Ollama's model list!")
        if summary["worker_model"] and summary["worker_model"] not in model_names:
            lines.append(f"\n**Warning**: Worker model `{summary['worker_model']}` is not in Ollama's model list!")
    else:
        lines.append("- **Status**: Offline")
        lines.append("- Start Ollama with `ollama serve` or open the Ollama app")

    return "\n".join(lines)


@mcp.tool()
async def setup_ollama_provider() -> str:
    """Configure Goose to use Ollama as its model provider.

    Sets GOOSE_PROVIDER=ollama and ensures OLLAMA_HOST and OLLAMA_TIMEOUT
    are configured in ~/.config/goose/config.yaml. Safe to run if already
    configured — will only update missing fields.
    """
    cfg = GooseConfig()
    changed = cfg.ensure_ollama_provider()

    client = _client()
    if not client.is_running():
        return (
            "Ollama provider configured in Goose config, but Ollama is not running.\n"
            "Start it with `ollama serve` or launch the Ollama app."
        )

    models = client.discover_models()
    if changed:
        msg = "Ollama configured as Goose provider."
    else:
        msg = "Ollama was already configured as the Goose provider."

    if models:
        msg += f"\n\n{len(models)} models available. Use `list_models` to see them all."
        msg += f"\nUse `switch_model <name>` to change the active model."
    else:
        msg += "\nNo models installed. Pull one with `ollama pull <model>`."

    return msg


@mcp.tool()
async def pull_model(model: str) -> str:
    """Download a model from the Ollama library.

    This may take a while for large models. The model will be available
    for use after the download completes.

    Args:
        model: The model to pull (e.g. 'llama3:8b', 'qwen3:14b').
    """
    client = _client()
    if not client.is_running():
        return "Ollama is not running."

    try:
        result = client.pull_model(model)
        return f"Model `{model}` pulled successfully: {result}"
    except Exception as e:
        return f"Failed to pull `{model}`: {e}"


# =============================================================================
# MCP Prompts (convenience templates)
# =============================================================================

@mcp.prompt()
def discover_and_switch() -> str:
    """Template: discover available models and help the user choose one."""
    return (
        "List all available Ollama models, show their specs, and help me "
        "choose the best one for my current task. Consider parameter count, "
        "quantization quality, and my VRAM budget."
    )


@mcp.prompt()
def optimize_model_assignment() -> str:
    """Template: recommend optimal model assignments for Goose roles."""
    return (
        "Analyze my available Ollama models and current Goose configuration. "
        "Recommend the best model for the main Goose model (should be the most "
        "capable) and the best worker model (should be fast and efficient). "
        "Then apply the changes."
    )

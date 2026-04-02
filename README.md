# goose-ollama-discover

An [MCP](https://modelcontextprotocol.io) extension for [Goose](https://github.com/block/goose) that auto-discovers local [Ollama](https://ollama.com) models and enables seamless model switching — directly from within Goose.

Goose's built-in model dropdown doesn't always surface every locally installed Ollama model (especially `hf.co/` community models). This extension solves that by querying the Ollama API directly and giving Goose full visibility into your local model library.

## Features

- **Auto-discovery** — Lists every Ollama model with rich metadata (family, parameter count, quantization, disk size, estimated VRAM usage)
- **Instant model switching** — Change the active Goose model or worker model without editing config files
- **Fuzzy matching** — Partial model name matching when switching (e.g., `switch_model nemotron` resolves to `nemotron-3-super:latest`)
- **VRAM management** — Preload models into VRAM or unload them to free memory
- **Search** — Find models by name, family, size, or quantization
- **Detailed model info** — Inspect modelfiles, parameters, and chat templates
- **Status dashboard** — See current Goose configuration alongside Ollama connection status
- **Model pulling** — Download new models from the Ollama library directly through Goose

## Installation

### Quick Install (Goose Deeplink)

Click to install directly into Goose:

```
goose://extension?name=ollama-discover&cmd=uvx&arg=goose-ollama-discover
```

### Manual Install

1. **Add to Goose config** (`~/.config/goose/config.yaml`):

```yaml
extensions:
  ollama-discover:
    enabled: true
    type: stdio
    cmd: uvx
    args:
      - goose-ollama-discover
    timeout: 300
```

2. **Or install from source**:

```bash
git clone https://github.com/santiagoaraoz/goose-ollama-discover
cd goose-ollama-discover
uv pip install -e .
```

Then add to Goose config:

```yaml
extensions:
  ollama-discover:
    enabled: true
    type: stdio
    cmd: goose-ollama-discover
    timeout: 300
```

### Using the Goose UI

1. Open Goose Desktop
2. Click the sidebar menu → **Extensions** → **Add custom extension**
3. Set type to **STDIO**
4. Set name to `ollama-discover`
5. Set command to `uvx goose-ollama-discover`

## Usage

Once installed, Goose gains access to these tools:

### Discovery

```
> list_models
Lists all 27 local Ollama models with metadata

> search_models qwen
Finds all Qwen-family models

> model_info nemotron-3-super:latest
Shows detailed modelfile, parameters, and template
```

### Switching Models

```
> switch_model minimax-m2.5-tools:latest
Switches Goose's main model (updates config.yaml)

> switch_worker_model devstral-small-2:Q8_0
Switches Goose's worker model

> switch_model nemotron
Fuzzy match — auto-resolves to nemotron-3-super:latest
```

### VRAM Management

```
> running_models
Shows models currently loaded in VRAM

> preload_model qwen3:14b
Loads a model into VRAM for instant inference

> unload_model qwen3:14b
Evicts model from VRAM to free memory
```

### Status & Configuration

```
> goose_model_status
Shows current Goose config + Ollama connection status

> setup_ollama_provider
Configures Goose to use Ollama (idempotent)
```

### Downloading New Models

```
> pull_model llama3:70b
Downloads a model from the Ollama library
```

## How It Works

1. **Discovery**: Queries Ollama's `/api/tags` endpoint to enumerate all installed models, then enriches each entry with metadata from `/api/ps` (loaded status) and heuristic VRAM estimation.

2. **Switching**: Reads and writes `~/.config/goose/config.yaml`, updating `GOOSE_PROVIDER`, `GOOSE_MODEL`, `GOOSE_WORKER_PROVIDER`, and `GOOSE_WORKER_MODEL` fields while preserving all other configuration.

3. **VRAM Management**: Uses Ollama's `keep_alive` parameter — `keep_alive=-1` to pin a model in VRAM, `keep_alive=0` to evict it.

4. **MCP Protocol**: Communicates with Goose via the Model Context Protocol over stdio, exposing tools and prompts that Goose renders natively in its UI.

## Configuration

The extension respects these environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_HOST` | `localhost:11434` | Ollama server address |
| `XDG_CONFIG_HOME` | `~/.config` | Base directory for Goose config |

## Requirements

- Python 3.12+
- Ollama installed and running
- Goose v1.20+ (MCP support)

## Development

```bash
git clone https://github.com/santiagoaraoz/goose-ollama-discover
cd goose-ollama-discover
uv pip install -e ".[dev]"
pytest
```

Test the MCP server directly:

```bash
mcp dev src/goose_ollama_discover/server.py
```

## License

MIT

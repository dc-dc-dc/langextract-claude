# langextract-claude

Claude (Anthropic) provider backend for [langextract](https://github.com/google/langextract). Registers a `claude/` model prefix so you can use Claude models seamlessly with the langextract extraction pipeline.

## Installation

```bash
uv add langextract-claude
```

Requires an `ANTHROPIC_API_KEY` environment variable.

## Usage

Import the package to register the provider, then use any `claude/` prefixed model ID with langextract:

```python
import langextract_claude  # registers the claude/ provider

import langextract as lx

# Sequential mode (default) — calls the Messages API per prompt
model = lx.providers.make_model("claude/claude-sonnet-4-5-20250929")

# Batch mode — uses the Message Batches API (50% cost savings)
model = lx.providers.make_model(
    "claude/claude-sonnet-4-5-20250929",
    use_batch_api=True,
)
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `use_batch_api` | `False` | Submit all prompts via the Batch API instead of sequential calls |
| `batch_poll_interval` | `60` | Seconds between batch status polls |
| `max_tokens` | `4096` | Max output tokens per request |

Any additional keyword arguments are forwarded to the Anthropic API (e.g. `temperature`, `system`).

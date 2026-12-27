# Inferix

Inferix is a compact, vLLM-inspired inference engine for serving Qwen models. It is being built in deliberate layers: a correct PyTorch model runtime first, followed by continuous batching, paged KV memory, and performance features such as CUDA Graphs and speculative decoding.

## Current milestone

Stage 1 provides a runnable FastAPI service foundation:

- `GET /health` for liveness and readiness checks
- `GET /v1/models` for the configured model identifier
- `inferix serve` command-line entry point
- Typed configuration and structured application metadata

No model weights are loaded yet. Qwen runtime support is the next stage.

## Requirements

- Python 3.9 or later

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
inferix serve
```

The server listens on `http://127.0.0.1:8000` by default.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

Use `inferix serve --help` to see host, port, model ID, and log-level options.

## Development

```bash
ruff check .
pytest
```

## Roadmap

1. Service foundation — complete
2. Qwen PyTorch runtime and single-request generation
3. Streaming OpenAI-compatible API
4. Request lifecycle, cancellation, and admission control
5. Continuous batching and paged KV cache
6. CUDA Graph decode acceleration
7. Speculative decoding and advanced optimizations
8. Browser playground, benchmarks, and release tooling


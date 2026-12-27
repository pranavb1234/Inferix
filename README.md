# Inferix

Inferix is a compact, vLLM-inspired inference engine for serving Qwen models. It is being built in deliberate layers: a correct PyTorch model runtime first, followed by continuous batching, paged KV memory, and performance features such as CUDA Graphs and speculative decoding.

## Current milestone

Stage 2 adds the single-request reference runtime:

- `GET /health` for liveness and readiness checks
- `GET /v1/models` for the configured model identifier
- `inferix serve` command-line entry point
- Typed configuration and structured application metadata
- Lazy PyTorch/Transformers checkpoint loading and tokenizer-backed decoding
- Greedy and temperature/top-p sampling through `inferix generate`

The reference runtime is intentionally single-request. It establishes correctness
before Inferix takes over prefill/decode batching and KV-cache ownership.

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

### Generate with Qwen

Install the optional runtime dependencies, then run one prompt locally:

```bash
python -m pip install -e ".[runtime,dev]"
inferix generate "Explain paged KV cache in one sentence." --device auto
```

The default checkpoint is `Qwen/Qwen3.5-2B`. It is a multimodal model, and this
first runtime milestone exercises its text-generation path through
`AutoProcessor` and `AutoModelForMultimodalLM`. Qwen requires a current version
of Transformers; if its model class is unavailable in a released version, install
Transformers from its `main` branch as specified by the Qwen model card. Use a
GPU with enough memory for the selected dtype; CPU is supported for functional
testing only.

## Development

```bash
ruff check .
pytest
```

## Roadmap

1. Service foundation — complete
2. Qwen PyTorch runtime and single-request generation — complete
3. Streaming OpenAI-compatible API
4. Request lifecycle, cancellation, and admission control
5. Continuous batching and paged KV cache
6. CUDA Graph decode acceleration
7. Speculative decoding and advanced optimizations
8. Browser playground, benchmarks, and release tooling


# Inferix

Inferix is a compact, vLLM-inspired inference engine for the text-only
`Qwen/Qwen3-0.6B` checkpoint. Version 1 includes a native PyTorch forward pass,
continuous batching, paged KV storage, an OpenAI-style chat endpoint, and a
browser playground with streaming and cancellation. The Transformers runtime
remains available as a reference.

## Requirements

- Python 3.9 or later

## Start on an Apple M1

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[runtime]"
inferix serve --device mps --dtype float16 --model-impl native \
  --batch-size 4 --kv-cache paged
```

Open [the playground](http://127.0.0.1:8000/). The first generation loads the
checkpoint and downloads it if it is missing from the model cache. You can
start with a short prompt to warm up the model before the demo.

This setup uses the native model, batches up to four requests, and selects
direct KV attention when PyTorch supports Metal shaders. Add
`--kv-attention dense --kv-gather copy` to select copy gather explicitly.
Prefix caching, chunked prefill, and speculative decoding are optional. CUDA
Graph replay is experimental and requires an NVIDIA GPU for verification.

```bash
curl http://127.0.0.1:8000/health
```

The health endpoint checks that the HTTP server is responding. The first
generation is the check that the model can load and run.

### Browser demo

1. **Stream a reply.** At [the playground](http://127.0.0.1:8000/), confirm that
   the server is **Connected**, the engine says **Native batched decode**, and
   **Stream response** is checked. Set temperature to `0`, max output tokens
   to `64`, and ask “Explain paged KV caching in one sentence.” Watch the text
   appear and check **Last response** for timing and token usage.
2. **Stop one request while another continues.** Open a second playground tab.
   In the first tab, set max output tokens to `256` and ask “Count from 1 to
   300, one number per line.” While that reply is streaming, send another prompt
   in the second tab. Once both are active, press **Stop** in the first tab.
   Its partial reply should be marked **Stopped** and the second reply should
   continue.
3. **Check cleanup.** When both requests have settled, open
   [the metrics endpoint](http://127.0.0.1:8000/v1/metrics). With the recommended
   flags, `requests.running` and `kv_cache.live_pages` should return to zero.
   A stopped stream increments `requests.cancelled`.

Turn off **Stream response** for a full reply. Use **New chat** to clear the
conversation in that tab. Use `inferix serve --help` for the other launch flags.

### Chat API

Start the server using the recommended M1 command above. Then send a
non-streaming request:


```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain paged KV cache."}],"max_tokens":32}'
```

Set `"stream": true` in the JSON body to receive Server-Sent Events.

Every response includes an `X-Request-ID` header. Cancel an active streamed
request with:

```bash
curl -X POST http://127.0.0.1:8000/v1/requests/REQUEST_ID/cancel
```

Inspect lifecycle counts with `curl http://127.0.0.1:8000/v1/metrics`.

## Benchmark baseline

See [RESULTS.md](RESULTS.md) for the M1 benchmark history. Add each new benchmark
result there in plain language, with the comparison and raw report filename.

Add `--metrics-path metrics/baseline.jsonl` to the server command to record JSON
lines with request latency, outcomes, and token usage when available.

With the server running, use a second terminal to run the repeatable workload:

```bash
python3 scripts/benchmark_prompts.py --output metrics/prompt-baseline.jsonl
```

The script sends one warm-up request followed by 25 prompts of varying input
lengths and output limits (16–192 tokens). Use `--count 5` for a quick check.
The client report saves each answer, actual token usage, and measured latency.
It also includes the request ID, which matches the server's JSONL records.
The server records the warm-up too. Use a new output filename for each run
and keep the model, device, and prompt count the same when comparing versions.

### Compare continuous batching

The reference server remains the default. Start the batched backend with
`inferix serve --device mps --batch-size 4 --metrics-path metrics/batched-server.jsonl`.
It admits requests between decode steps, groups active sequences into a single
model forward pass, and limits pending requests with `--queue-size` (default 32).
This backend serves streamed or full replies for text-only Qwen3 and supports
up to 4096 tokens per request, including the prompt and output budget.

Compare with an existing 25-request sequential baseline:

```bash
python3 scripts/benchmark_prompts.py \
  --baseline metrics/prompt-baseline.jsonl --output metrics/prompt-batched.jsonl
```

To measure batches, collect a fresh reference run with the default server
and then repeat against the batched server. Use the same concurrency for both:

```bash
# With the reference server running
python3 scripts/benchmark_prompts.py --concurrency 4 --output metrics/reference-c4.jsonl
# After restarting with --batch-size 4
python3 scripts/benchmark_prompts.py --concurrency 4 \
  --baseline metrics/reference-c4.jsonl --output metrics/batched-c4.jsonl
```

The comparison reports median client latency, aggregate output throughput,
generated token totals, and exact text matches. Keep the same device, dtype,
and checkpoint revision for both runs.

### Compare batched streaming with full replies

Run both commands against the same batched server. The streaming report includes
time to the first visible text chunk and compares total token usage and output
text with the full-reply run.

```bash
python3 scripts/benchmark_prompts.py --count 5 --concurrency 4 \
  --output metrics/batched-json.jsonl
python3 scripts/benchmark_prompts.py --count 5 --concurrency 4 --stream \
  --baseline metrics/batched-json.jsonl --output metrics/batched-sse.jsonl
```

### Compare paged KV storage

Start the server with the same settings you used for the dense batching run,
plus `--kv-cache paged`:

```bash
inferix serve --device mps --batch-size 4 --kv-cache paged
```

Use your dense batching report as the baseline to isolate the cache change:

```bash
python3 scripts/benchmark_prompts.py --concurrency 4 \
  --baseline metrics/batched-c4.jsonl --output metrics/paged-c4.jsonl
curl http://127.0.0.1:8000/v1/metrics
```

Match the prompt count, concurrency, device, and dtype from the dense run.
The pool allocates 16-token pages lazily, appends new tokens to existing pages,
and recycles pages when a request ends. `kv_cache` reports live, reserved, and
peak live pages and the bytes reserved by the pool. Expect live pages to return
to zero once the workload finishes. Reserved pages stay available for reuse;
the byte count covers the pool and excludes model weights and scratch tensors.
Decode still gathers pages into dense tensors for PyTorch attention. The
benchmark measures the cost of paging and gathering with this implementation.

### Compare CUDA Graph decode

On an NVIDIA CUDA machine, run the benchmark against eager decode and then
against CUDA Graph decode on the same GPU. Use one extra concurrent warm-up
round on both runs so the graph can be captured before the timed workload.

```bash
# Start eager decode in the server terminal
inferix serve --device cuda --batch-size 4 --kv-cache paged
# In the client terminal
python3 scripts/benchmark_prompts.py --concurrency 4 --warmup-batches 1 \
  --output metrics/cuda-eager-c4.jsonl
# Restart the server with graph replay enabled
inferix serve --device cuda --batch-size 4 --kv-cache paged --cuda-graphs
# In the client terminal
python3 scripts/benchmark_prompts.py --concurrency 4 --warmup-batches 1 \
  --baseline metrics/cuda-eager-c4.jsonl --output metrics/cuda-graph-c4.jsonl
curl http://127.0.0.1:8000/v1/metrics
```

The counters include warm-up. A nonzero `cuda_graphs.replays` confirms the graph
ran, and `capture_failures` should be zero. One captured shape covers full batches with up to
256 cached tokens per sequence. Prefill, partial batches, and longer sequences
use eager execution. KV gathering and token sampling still run outside the
graph. CPU and Apple MPS use the existing eager backend.
Run `pytest tests/test_cuda_decode.py` on the CUDA machine to verify replay
against eager decode with changing inputs.

### Engine benchmarks and token parity

Run these directly from the project folder with the runtime dependencies installed.
The HTTP server is optional. Use your existing M1 device and dtype settings:

```bash
python3 scripts/engine_benchmark.py --device mps --output metrics/parity-case18.json parity
python3 scripts/engine_benchmark.py --device mps --output metrics/engine-paged-ab.json sweep
```

The parity check compares greedy token IDs against the reference generator.
It runs the selected prompt alone and alongside nearby cases, then reports the
first different token and each arm's two highest-scoring candidates. The
neighboring prompts form a controlled batch. Their timing and grouping can
differ from the original HTTP run. Use `parity --case N` for another case.

The sweep shares one checkpoint and alternates dense and paged runs after
warming each backend for each prompt length. It uses seeded synthetic token
IDs, variable prompt lengths within a batch, and fixed output lengths. Its
throughput numbers come from the uninstrumented runs. Separate synchronized
runs measure prefill, total decode, KV packing, and decode KV writeback.
Packing and writeback are subsets of decode. The report also counts logical
KV bytes written by writeback, excluding reads and temporary allocations.
CUDA reports peak tensor allocations. MPS reports the largest allocation seen
at the sampled boundaries, which may miss transient allocations. These
measurements are separate from the 25-request HTTP benchmark.

Compare against the previous M1 engine sweep with the same workload:

```bash
python3 scripts/engine_benchmark.py --device mps --output metrics/engine-writeback-mps.json \
  sweep --output-tokens 8 --requests 4 --repeats 3 --baseline metrics/engine-paged-ab-mps.json
```

Each arm's throughput is compared with its prior median. The prior report has
no separate writeback timing, so compare writeback between arms in the new report.

To compare the two paged gather implementations in the same process, use the
writeback report as the baseline:

```bash
python3 scripts/engine_benchmark.py --device mps --output metrics/engine-gather-repeat-mps.json \
  sweep --output-tokens 8 --requests 4 --repeats 3 --compare-gathers \
  --baseline metrics/engine-writeback-mps.json
```

The indexed arm gathers once per layer using a shared token index. In the
M1 experiment it reduced gather time for the longest workload, while throughput
fell. The server defaults to copy gather.
It uses a growing slab, so reserved page bytes can exceed live KV bytes.
Compare `kv_pack_ms`, `kv_writeback_ms`, and uninstrumented throughput together.
To try it in the server, add `--kv-gather indexed` alongside `--kv-cache paged`.

For a short smoke test, run `sweep --prompt-lengths 16 --output-tokens 4 --requests 4 --repeats 1`.

### Compare speculative decode on Apple Silicon

Enable prompt lookup with `inferix serve --device mps --batch-size 4 --kv-cache paged --speculate 3`.
Copy gather is the default. Greedy requests can propose up to three tokens
from a repeated suffix in their prompt or generated history. The target model
verifies the draft in one causal forward pass. The engine commits only the
verified prefix and the target's next token. Sampled batches and batches
without drafts use ordinary decode. This method uses one Qwen checkpoint.

Compare the current paged baseline on the same synthetic workload, then measure
a separate workload made up of repeated patterns:

```bash
python3 scripts/engine_benchmark.py --device mps --output metrics/speculation-check.json \
  sweep --output-tokens 8 --requests 4 --repeats 3 --compare-speculation \
  --baseline metrics/engine-gather-mps.json
python3 scripts/engine_benchmark.py --device mps --output metrics/speculation-repeat-check.json \
  sweep --prompt-lengths 64 --output-tokens 16 --requests 4 --repeats 3 \
  --compare-speculation --workload repeated
```

Read throughput alongside proposal, acceptance, and exact token-match counts.
The repeated-pattern run has its own eager control. Its throughput measures a
different workload from the saved random-token baseline.

### Compare prefix caching on Apple Silicon

Prefix caching is opt-in for the native paged backend. The worker retains
complete 16-token prompt pages when their tokens match exactly. On a hit,
Inferix processes only the uncached suffix and always computes the last prompt
token for the next-token scores. The cache is local to this server process.

```bash
# Start the control server; caching is off by default.
inferix serve --device mps --batch-size 4 --kv-cache paged --model-impl native
# In a second terminal:
python3 scripts/benchmark_prompts.py --count 5 --concurrency 4 --stream \
  --shared-prefix-repeats 12 --output metrics/prefix-off.jsonl
# Restart the server with the same settings and prefix caching enabled.
inferix serve --device mps --batch-size 4 --kv-cache paged --model-impl native \
  --prefix-cache-pages 64
# In the client terminal:
python3 scripts/benchmark_prompts.py --count 5 --concurrency 4 --stream \
  --shared-prefix-repeats 12 --baseline metrics/prefix-off.jsonl \
  --output metrics/prefix-on.jsonl
```

The benchmark alternates different user prompts behind one shared system prompt.
Its warm-up uses a different prompt, so the measured workload begins with a cold
shared prefix. Compare first-text time, throughput, and cached token counts.
`/v1/metrics` shows cache hits, retained pages, and evictions. Retained pages can
stay live after all requests finish. They count toward the configured prefix
budget and are released at eviction or shutdown.

### Generate with Qwen3

Install the optional runtime dependencies, then run one prompt locally:

```bash
python -m pip install -e ".[runtime,dev]"
inferix generate "Explain paged KV cache in one sentence." --device auto
```

The default checkpoint is `Qwen/Qwen3-0.6B`, a 0.6B-parameter text-only causal
language model. It uses `AutoTokenizer` and `AutoModelForCausalLM`, the same
decoder-only execution structure Inferix will optimize with a paged KV cache.
Use `--device mps` on Apple Silicon, `--device cuda` on NVIDIA, or `--device cpu`
for a slow functional test.

### Compare chunked prefill on Apple Silicon

Add `--prefill-chunk-size 128 --mixed-prefill` to the M1 launch command to put
prompt chunks and active generation tokens in one model forward pass. The
shared pass runs projections and the feed-forward network across the packed
tokens. Each request still attends to its own history. Check
`chunked_prefill.mixed_steps` in `/v1/metrics` to see how often the two kinds of
work ran together. This mode requires speculation and CUDA Graphs to be off.

Chunked prefill is opt-in for the native paged backend. The worker rotates
unfinished prompts through a token-limited prefill step, then gives active
requests a decode step. These are separate model calls. Intermediate chunks
store KV pages and skip the vocabulary projection, which is needed only
at the end of the prompt. Prefix caching can be enabled separately.

```bash
# Start the native control server with chunking and prefix caching off.
inferix serve --device mps --batch-size 4 --kv-cache paged --model-impl native
# In the client terminal
python3 scripts/benchmark_prompts.py --count 6 --concurrency 4 --stream \
  --mixed-prefill --shared-prefix-repeats 18 --output metrics/chunked-off.jsonl
# Restart the server with 128-token chunks.
inferix serve --device mps --batch-size 4 --kv-cache paged --model-impl native \
  --prefill-chunk-size 128
# In the client terminal
python3 scripts/benchmark_prompts.py --count 6 --concurrency 4 --stream \
  --mixed-prefill --shared-prefix-repeats 18 --baseline metrics/chunked-off.jsonl \
  --output metrics/chunked-on.jsonl
```

The driver makes every third prompt long and reports first-text latency
separately for the long and short groups. Compare both groups alongside
aggregate output throughput. `/v1/metrics` reports the largest observed chunk
and how often decode ran while a prefill was still unfinished.

### Requeue requests under KV memory pressure

Add `--kv-capacity-pages 30` to the native paged M1 launch command to cap the KV
pool at 30 pages. When an upcoming write would exceed the budget, Inferix
pauses newer work, releases its KV pages, and lets older work proceed. It
rebuilds the paused request's cache from its prompt and the tokens already
generated, then continues the same HTTP response. The Stop button also cancels
paused requests.

Each page holds 16 tokens. Set the budget high enough for the largest single
prompt plus its requested output. The limit controls KV pages, and model weights
and temporary GPU buffers have their own memory costs. This mode requires native
paged KV with speculative decoding and CUDA Graphs off. The `kv_pressure`
section of `/v1/metrics` shows pauses, resumptions, and replay work.

### Native Qwen3 forward pass

Inferix can run the Qwen3-0.6B forward pass with its own PyTorch model layers.
It loads the same safetensors weights, keeps the word embeddings and output head
tied, and uses the existing scheduler and KV cache interface. The native backend
supports dense, text-only Qwen3 with standard RoPE and full causal attention.
Transformers remains the default and still supplies the tokenizer, checkpoint
metadata, and the dynamic cache interface used by both backends.

```bash
python3 scripts/check_native_qwen.py --device mps --output metrics/native-logits-check.json
inferix serve --device mps --batch-size 4 --kv-cache paged --model-impl native
```

For a matched benchmark, first run the same server command with
`--model-impl transformers`. Use the five-prompt, concurrency-four streaming
workload against each server and save each run under a different filename.

```bash
# While the Transformers backend is running
python3 scripts/benchmark_prompts.py --count 5 --concurrency 4 --stream \
  --output metrics/qwen3-transformers-check.jsonl
# After restarting with the native backend
python3 scripts/benchmark_prompts.py --count 5 --concurrency 4 --stream \
  --baseline metrics/qwen3-transformers-check.jsonl --output metrics/qwen3-native-check.jsonl
```

## Development

```bash
python -m pip install -e ".[runtime,dev]"
ruff check .
pytest
```

The Metal-specific tests require MPS access. The CUDA Graph replay test requires
an NVIDIA GPU. See [RESULTS.md](RESULTS.md) for the hardware checks and known
performance tradeoffs.


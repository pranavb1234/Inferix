# Inferix benchmark results

These runs used Qwen3-0.6B on an Apple M1 with 8 GB of unified memory. The
engine reports record MPS, FP16, PyTorch 2.8.0, and Transformers 4.57.6.
Higher output tokens per second is better. Lower latency is better.

The HTTP benchmark measures the whole request, including queueing and the
response. The engine benchmark measures generation without HTTP. Compare
numbers within the same workload and use the paired runs when evaluating a change.
The raw reports named below are local files under `metrics/`.

## HTTP baseline, continuous batching, and paged KV

All runs used the same 25 prompts and generated 1,736 output tokens. The first
row ran one request at a time. The next three used up to four concurrent requests.

| Backend | Concurrency | Median request latency | Output tokens/s |
| --- | ---: | ---: | ---: |
| Reference, original sequential run | 1 | 4.70 s | 12.27 |
| Reference | 4 | 22.50 s | 10.81 |
| Dense continuous batching | 4 | 14.55 s | 14.31 |
| Paged batching, copy gather | 4 | 12.08 s | 17.57 |

At concurrency four, batching improved throughput by **32%** over the reference.
Paged KV improved it by another **23%** over dense batching in this run. From
reference to paged batching, throughput rose **63%** and median latency fell
**46%**. These are results for this HTTP workload.

Dense and paged batching produced identical text on all 25 prompts. Both matched
the reference on 24 of 25 prompts. A separate MPS check reproduced the case 18
mismatch at output token 59. Two nearly tied FP16 candidates swapped order in a
mixed batch. Dense and paged chose the same candidate, and the single-request
dense run matched the reference.

Reports: `prompt-baseline.jsonl`, `reference-c4.jsonl`, `batched-c4.jsonl`,
`paged-c4.jsonl`, and `parity-case18-mps.json`.

## Engine sweep and KV writeback

Each workload had four requests and eight output tokens per request. Input
length varied within the batch. The first sweep established the engine baseline.
The second repeated the sweep and separately timed the work of saving KV data
after each decode step.

| Max prompt tokens | First sweep: dense / paged tok/s | Writeback sweep: dense / paged tok/s | Writeback: dense / paged |
| ---: | ---: | ---: | ---: |
| 32 | 16.28 / 17.64 | 16.65 / 18.42 | 193.9 / 26.8 ms |
| 128 | 12.10 / 13.12 | 11.60 / 14.00 | 232.3 / 28.0 ms |
| 512 | 6.55 / 7.63 | 7.21 / 7.17 | 361.6 / 34.5 ms |

Paged KV saved only new entries, cutting writeback time by **86–90%** in this
sweep. At 512 prompt tokens, dense wrote 849 MiB of logical KV data and paged
wrote 2.6 MiB. Whole-generation throughput at that length was effectively tied
in the writeback sweep. The first sweep has no separate writeback timing.

Reports: `engine-paged-ab-mps.json` and `engine-writeback-mps.json`.

## KV gather experiment

The indexed gather used one token index per layer to assemble the attention
inputs. The sweep compared it with copy gather on the same workload and kept
the writeback sweep as a historical baseline.

| Max prompt tokens | Saved paged baseline tok/s | Copy tok/s | Indexed tok/s | Gather time: copy / indexed |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 18.42 | 17.70 | 17.96 | 109.5 / 109.4 ms |
| 128 | 14.00 | 14.19 | 13.33 | 200.4 / 210.9 ms |
| 512 | 7.17 | 7.06 | 4.10 | 596.5 / 544.6 ms |

At 512 tokens, indexed gather took **9% less time**, but generation throughput
fell **42%** versus the copy path in the same run. A second experiment gathered
all layers at once. It slowed the 128-token case, and the 512-token run was stopped
after nine minutes without a result. Copy gather was the default for this test.

Report: `engine-gather-mps.json` (completed per-layer sweep).

## CUDA Graph decode

CUDA Graphs shipped as an opt-in experiment. The fixed-buffer CPU parity test
passed. CUDA replay and throughput still need verification on an NVIDIA GPU.
The M1 results in this file use eager execution.

## Speculative decode

Prompt lookup proposes tokens from repeated text. Qwen verifies them before the
engine commits them. Both benchmark arms used paged KV with copy gather.
Throughput is the median of three runs.

| Workload | Saved baseline tok/s | Ordinary decode, same run tok/s | Speculative decode tok/s | Draft tokens accepted per run |
| --- | ---: | ---: | ---: | ---: |
| Random, up to 32 prompt tokens | 17.70 | 18.80 | 18.19 | 0 |
| Random, up to 128 prompt tokens | 14.19 | 12.40 | 14.90 | 3 of 3 |
| Random, up to 512 prompt tokens | 7.06 | 7.67 | 8.10 | 2 of 2 |
| Repeated pattern, up to 64 prompt tokens | — | 19.14 | 51.62 | 44 of 44 |

The repeated-pattern workload ran **2.70× faster**. Its KV gather time fell from
339.5 to 64.0 ms and writeback fell from 68.8 to 9.8 ms. Every profiled output
matched ordinary greedy decode token for token. The random workload accepted
too few draft tokens to establish a general speedup. Speculation remains opt-in.

Reports: `engine-speculation-mps.json` and `engine-speculation-repeat-mps.json`.

## Browser playground smoke checks

The playground uses the same chat endpoint as the HTTP benchmark. On the M1,
the live Qwen server returned a full reply with token usage, streamed text
through completion, and returned a cancelled finish event after a stop request.
These are functionality checks. The engine throughput baselines above still
apply to their original workloads.

## Batched streaming and Stop

Five matched prompts ran on the same M1 server at concurrency four, with paged
KV and copy gather in both arms. These were single runs, each after a warm-up.

| Response mode | Median completion latency | Output tokens/s | Median first visible text |
| --- | ---: | ---: | ---: |
| Full JSON reply | 6.13 s | 16.19 | — |
| Streamed reply | 5.61 s | 16.43 | 0.43 s |

Both runs generated 184 tokens, and all five answers matched exactly. This small
test showed similar throughput while streaming made part of the reply visible
sooner. The first-text timing is a client measurement of visible text.

On the live M1 server, two streams overlapped. Stopping one left the other
running, and closing a separate stream also cancelled its request. Live KV pages
returned to zero. The playground Stop handler was exercised with a test client
against the real server. A scheduler test also verified that a cancelled queued
request is removed while the active slot stays occupied.

Reports: `playground-batched-json-mps.jsonl` and `playground-batched-sse-mps.jsonl`.

## Native Qwen3 forward pass

The native backend loads the same Qwen3-0.6B checkpoint and runs the model layers
in PyTorch. On M1 Metal in FP16, **all logits matched exactly at all 33 checked
positions**. The check covered 12 unpadded prefill positions, 15 valid positions
from mixed-length prefill, and 6 positions from cached decode. The mixed-length
test gives unused padding queries a valid attention key so Metal never has to
compute attention over a fully masked row.

I alternated the two backends over three paired runs. Each run used the same
five streaming prompts, concurrency four, paged KV, and copy gather. Each
generated 184 output tokens. The fresh rows report the median across runs.

| Backend | Output tokens/s | Median completion | Median first visible text |
| --- | ---: | ---: | ---: |
| Saved Transformers streaming baseline, one run | 16.43 | 5.61 s | 0.43 s |
| Fresh Transformers, three runs | 14.25 | 6.66 s | 0.59 s |
| Native, three runs | 15.62 | 6.44 s | 0.58 s |

Native throughput was **9.6% higher than fresh Transformers** and **4.9% below
the saved baseline**. That spread is reason to treat these as workload results
rather than a general speedup. The paired HTTP replies matched on 14 of 15
requests. The one differing prompt also varied across Transformers runs.
Transformers remains the default and native is selectable with
`--model-impl native` on the batched server.

Reports: `native-qwen3-logits-checked-mps.json`, `qwen3-transformers-{1,2,3}-mps.jsonl`,
and `qwen3-native-{1,2,3}-mps.jsonl`.

## Native Qwen3 prefix caching

Both arms ran native Qwen3-0.6B in FP16 on the M1, with paged KV, copy gather,
streaming, and concurrency four. Five different user prompts shared one long
system prompt, for **481–485 input tokens per request**. Each server started
with a cold shared prefix. We alternated the run order across three paired
runs. Every run generated 184 output tokens.

| Prefix cache | Output tokens/s | Median completion latency | Median time to first text |
| --- | ---: | ---: | ---: |
| Off | 7.73 | 14.67 s | 1.78 s |
| On, 64-page limit | 8.50 | 13.14 s | 1.31 s |

These are medians across the three runs. Caching brought first text **26%
sooner** and increased throughput **10%** on this shared-prefix workload.
Four of five requests per run reused 464 tokens each. All **15 paired replies
matched exactly**. The server retained 34 pages after each cached run, with
zero evictions. The Metal correctness test also verified that a warm request
processed only its uncached suffix.

This compares the same native backend with caching off and on. The earlier
native benchmark used much shorter prompts and remains a separate baseline.
Prefix caching stays opt-in.

Reports: `prefix-off-{1,2,3}-mps.jsonl` and `prefix-on-{1,2,3}-mps.jsonl`.

## Chunked prefill on mixed short and long prompts

Both arms used native Qwen3-0.6B in FP16 on the M1, with paged KV, copy gather,
streaming, concurrency four, and prefix caching off. Each run had four short
prompts (19–23 tokens) and two long prompts (709–712 tokens), and generated 280
output tokens. We alternated the order across three paired runs. The table
shows medians across runs.

| Metric | Chunking off | 128-token chunks |
| --- | ---: | ---: |
| Short prompts, first visible text | 1.22 s | 0.51 s |
| Long prompts, first visible text | 2.67 s | 5.71 s |
| Median time to finish, all prompts | 17.59 s | 15.55 s |
| Output throughput | 8.38 tok/s | 8.96 tok/s |

The short replies began **59% sooner**. The long prompts took **2.14× as long**
to show first text. Median throughput rose about **7%**, but the ranges
overlapped (8.28–9.24 tok/s off and 6.82–9.21 tok/s on). The clearest result
is the latency tradeoff between short and long prompts. Chunking stays opt-in.

All **18 paired replies matched exactly**. Each chunked run recorded 12 decode
steps while a prompt was unfinished. A Metal test also matched full-prefill
output when a chunk crossed a KV page boundary and verified that cancelling
between chunks released that request's pages.

Reports: `chunked-prefill-off-{1,2,3}-mps.jsonl` and
`chunked-prefill-on-{1,2,3}-mps.jsonl`.

## v1 release smoke test

Built and installed the `1.0.0` wheel in a temporary directory. The packaged
server on the M1 served the playground assets and generated real Qwen replies
using the recommended native, FP16, four-slot, paged-copy configuration.
Two streams overlapped. Stopping one let the other finish, and live KV pages
returned to zero.

The five-prompt streaming demo generated 184 tokens at **16.54 tok/s**.
Median time to first visible text was **0.44 s**, and median time to finish
was **6.06 s**. This is a single release smoke run. All five answers matched
two earlier native runs, and four matched the third run, which had already
shown a different answer for the fifth prompt.

With Metal enabled, **42 tests passed**. The CUDA Graph replay test skipped
because this machine has no NVIDIA GPU.

Report: `v1-m1-demo.jsonl`.

## Direct KV attention on the M1

The prototype reads cached keys and values directly from their pages during
single-token decode using a Metal shader. New keys and values still get written
back to the pages. Prompt processing uses the existing attention path.

The engine benchmark compared the current copy gather baseline with direct
attention on the same 8 GB M1, using native Qwen3-0.6B in FP16. Each workload
used four requests with unequal, seeded synthetic prompt lengths and eight greedy
output tokens per request. Prefix caching, chunked prefill, and speculation were
off. Both modes warmed up before three alternating timed runs and three
separate profiled runs per workload through 512 prompt tokens. At 1,024 tokens,
each mode had one timed run and one profiled run after warm-up. Throughput
includes prompt processing and generation, with the engine called directly.

| Maximum prompt length | Copy gather | Direct KV attention | Throughput change | Exact replies |
| ---: | ---: | ---: | ---: | ---: |
| 32 tokens | 18.39 tok/s | 21.45 tok/s | +17% | 12/12 |
| 128 tokens | 13.88 tok/s | 17.43 tok/s | +26% | 12/12 |
| 512 tokens | 7.10 tok/s | 9.75 tok/s | +37% | 12/12 |
| 1,024 tokens (one pair) | 0.97 tok/s | 1.44 tok/s | +48% | 4/4 |

At 512 prompt tokens, copy gather took a median **601 ms** per profiled run.
Direct attention removed that step, and median decode time fell from **2.71 s
to 1.28 s**. Exact replies were checked by comparing generated token IDs in
the profiled runs. The 1,024-token run also showed a large difference in prompt
processing time between the two modes, so its throughput is a preliminary
measurement. Copy gather was still the default during this benchmark.

On the M1, **43 tests passed** and the CUDA-only replay test skipped. A real
checkpoint smoke test also returned the same reply over JSON and streaming HTTP
with direct decode, chunked prefill, and prefix caching enabled.

Reports: `metrics/engine-direct-attention-mps.json` and
`metrics/engine-direct-attention-1024-mps.json`.

To reproduce the comparison on Metal with the checkpoint already cached:

```bash
HF_HUB_OFFLINE=1 python scripts/engine_benchmark.py \
  --device mps --batch-size 4 --output metrics/direct-attention-rerun.json \
  sweep --compare-direct-attention --prompt-lengths 32 128 512 \
  --requests 4 --output-tokens 8 --repeats 3
```

For the 1,024-token check, use `--prompt-lengths 1024 --repeats 1` and a new
output filename.

To try it in the playground, add `--kv-attention metal-direct` to the recommended
M1 server command with native Qwen3 and paged KV.

## Direct KV attention with real HTTP prompts on the M1

Both modes ran native Qwen3-0.6B in FP16 with four server batch slots. The
client used streaming HTTP with either one or four requests in flight. Each run
used five short prompts (19–31 input tokens) and three document questions
(336–371 input tokens), with greedy decoding and output caps of 16–28 tokens.
Prefix caching, chunked prefill, and speculation were off. Each mode ran twice
at each concurrency in a fresh server, with warm-up excluded and the order
reversed in the second round.

| Metric | 1 in flight, copy | 1 in flight, direct | 4 in flight, copy | 4 in flight, direct |
| --- | ---: | ---: | ---: | ---: |
| Median throughput | 8.77 tok/s | **12.13 tok/s (+38%)** | 11.96 tok/s | **21.53 tok/s (+80%)** |
| Median time to first text, short | 238 ms | 226 ms | 441 ms | 285 ms |
| Median time to first text, long | 720 ms | 623 ms | 838 ms | 716 ms |
| Median time to finish | 2.14 s | 1.72 s | 6.76 s | 3.83 s |
| Peak sampled PyTorch MPS tensor allocation | 1.21 GiB | 1.19 GiB | 1.65 GiB | 1.27 GiB |
| Peak sampled Metal driver allocation | 2.36 GiB | 2.26 GiB | 2.00 GiB | 2.23 GiB |

All **32 paired HTTP replies** matched on streamed text, token counts, and
finish reason. Each run generated 180 output tokens and returned to zero live
KV pages. Direct KV improved throughput and first-text latency at both
concurrency levels. With four in flight, PyTorch allocated less tensor memory
while the Metal driver allocated more overall. Memory was sampled every 50 ms
and reports the highest sampled value across both runs. Latency medians pool
requests across the two runs. The run length was eight requests per server.
Copy gather was still the default during this benchmark.

The benchmark runner and eight raw reports are in [metrics/direct-kv-real-mps/](metrics/direct-kv-real-mps/).

## Shared prefill and decode forward passes on the M1

Native FP16 Qwen3 on the M1 now selects direct KV attention automatically
when the Metal shader API is available. Use `--kv-attention dense --kv-gather
copy` to select copy gather.

Both benchmark modes used direct KV, 128-token prompt chunks, four concurrent
HTTP streams, and the same eight real prompts from the previous benchmark.
Each mode ran twice with the order reversed in the second round. The only
change was `--mixed-prefill`, which packs prompt chunks and decode tokens
into one model forward pass. Attention keeps each request's history separate.

| Metric | Separate passes | Shared pass |
| --- | ---: | ---: |
| Median throughput | 20.76 tok/s | **24.87 tok/s (+20%)** |
| Median time to first text, short prompts | 589 ms | 734 ms |
| Median time to first text, long prompts | 1,361 ms | 1,060 ms |
| Median time to finish | 3.87 s | 3.18 s |
| Peak sampled PyTorch MPS tensor allocation | 1.26 GiB | 1.37 GiB |
| Peak sampled Metal driver allocation | 2.25 GiB | 2.26 GiB |

All **16 paired replies** matched on streamed text, token counts, and finish
reason. Each mixed run recorded **14 shared forward passes**, and every run
finished with zero live KV pages. Mixed batching stays opt-in because short
replies started later in this workload.

The benchmark runner and four raw reports are in [metrics/mixed-prefill-mps/](metrics/mixed-prefill-mps/).

## Pausing and resuming under KV pressure on the M1

Both modes served the same eight real prompts over streaming HTTP at
concurrency four, using native FP16 Qwen3-0.6B, direct KV, and mixed batches
with 128-token chunks. Each mode ran twice, reversing order in the second
round. The constrained arm used `--kv-capacity-pages 30`; the control used
the stock lazily allocated pool. Prefix caching and speculation were off.

| Metric | Stock pool | 30-page pool |
| --- | ---: | ---: |
| Peak live KV pages | 66 | 30 |
| Peak reserved KV storage | 126.1 MiB | 52.6 MiB |
| Median throughput | 21.08 tok/s | 17.82 tok/s (−15%) |
| Median time to first text, short prompts | 448 ms | 1,431 ms |
| Median time to first text, long prompts | 1,191 ms | 2,245 ms |

The smaller pool used **58% less reserved KV storage**. Across its two runs,
the engine paused and resumed four requests, two of which had already
begun generating. It rebuilt 766 tokens of cache state. All **16 paired
replies** matched on streamed text, token counts, and finish reason. Every
run ended with zero live pages and zero failed requests. The tighter budget
traded speed and response start time for a smaller KV pool. Stock sizing
remains the default.

The benchmark runner and four raw reports are in [metrics/kv-pressure-mps/](metrics/kv-pressure-mps/).

## How to record the next result

Update this file with each benchmark milestone. Say what changed, which
baseline and workload you used, and what happened in plain language. Include
the result for both paths, the correctness check, and the raw report filename.
Record regressions and incomplete runs too. When comparing performance, use
the same model, device, settings, and workload for both paths.

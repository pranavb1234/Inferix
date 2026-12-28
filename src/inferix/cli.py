"""Parses CLI flags and launches the HTTP server or one-shot generation."""

import argparse
from collections.abc import Sequence
from typing import Optional

import uvicorn

from inferix.config import ModelConfig, ServerConfig
from inferix.engine.batching import MAX_CONTEXT, PAGE_SIZE
from inferix.engine.runtime import GenerationRequest, QwenRuntime
from inferix.server.app import create_app


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inferix", description="Serve models with Inferix.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    serve = subcommands.add_parser("serve", help="Start the Inferix HTTP server.")
    serve.add_argument("--host", default="127.0.0.1", help="Interface to bind.")
    serve.add_argument("--port", default=8000, type=int, help="Port to bind.")
    serve.add_argument("--model-id", default="Qwen/Qwen3-0.6B", help="Model identifier.")
    serve.add_argument("--model-impl", choices=("transformers", "native"), default="transformers")
    serve.add_argument("--prefix-cache-pages", type=int, default=0, help="Retained prefix pages.")
    serve.add_argument("--prefill-chunk-size", type=int, default=0, help="Prompt tokens per chunk.")
    serve.add_argument(
        "--mixed-prefill", action="store_true", help="Batch prompt and decode tokens.",
    )
    serve.add_argument("--batch-size", type=int, default=1, help="Use 2–8 for batched decoding.")
    serve.add_argument("--queue-size", type=int, default=32, help="Pending batched requests.")
    serve.add_argument("--kv-cache", choices=("dense", "paged"), default="dense")
    serve.add_argument(
        "--kv-capacity-pages", type=int, default=0,
        help="Cap live KV pages and requeue newer requests under pressure. Zero uses stock sizing.",
    )
    serve.add_argument("--kv-gather", choices=("copy", "indexed"), default="copy")
    serve.add_argument(
        "--kv-attention", choices=("auto", "dense", "metal-direct"), default="auto",
        help="Auto enables direct KV for supported native FP16 MPS. Dense uses KV gather.",
    )
    serve.add_argument("--speculate", type=int, default=0, help="Prompt-lookup draft tokens (0–4).")
    serve.add_argument("--cuda-graphs", action="store_true", help="Capture full decode batches.")
    serve.add_argument("--device", default="auto", help="PyTorch device: auto, cuda, mps, or cpu.")
    serve.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float16", "bfloat16", "float32"),
        help="PyTorch model dtype.",
    )
    serve.add_argument(
        "--metrics-path",
        help="Optional JSONL path used to persist per-request baseline metrics.",
    )
    serve.add_argument(
        "--log-level",
        default="info",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        help="Server logging verbosity.",
    )
    generate = subcommands.add_parser(
        "generate", help="Generate text using one local Qwen request."
    )
    generate.add_argument("prompt", help="Prompt to generate from.")
    _add_model_options(generate)
    return parser


def _add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B", help="Model identifier or path.")
    parser.add_argument("--device", default="auto", help="PyTorch device: auto, cuda, mps, or cpu.")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float16", "bfloat16", "float32"),
        help="PyTorch model dtype.",
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=128, help="Maximum generated tokens."
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7, help="Sampling temperature; 0 is greedy."
    )
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling probability.")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        if not 1 <= args.batch_size <= 8 or args.queue_size < 1:
            parser.error("--batch-size must be 1–8 and --queue-size must be positive")
        if args.model_impl == "native" and args.batch_size == 1:
            parser.error("--model-impl native requires --batch-size of at least 2")
        if not 0 <= args.prefix_cache_pages <= 256:
            parser.error("--prefix-cache-pages must be between 0 and 256")
        if args.prefix_cache_pages and (args.model_impl != "native" or args.kv_cache != "paged"):
            parser.error("--prefix-cache-pages requires --model-impl native and --kv-cache paged")
        if not 0 <= args.prefill_chunk_size <= 4096:
            parser.error("--prefill-chunk-size must be between 0 and 4096")
        if args.prefill_chunk_size and (args.model_impl != "native" or args.kv_cache != "paged"):
            parser.error("--prefill-chunk-size requires --model-impl native and --kv-cache paged")
        if args.kv_cache == "paged" and args.batch_size == 1:
            parser.error("--kv-cache paged requires --batch-size of at least 2")
        if args.kv_gather == "indexed" and args.kv_cache != "paged":
            parser.error("--kv-gather indexed requires --kv-cache paged")
        if not 0 <= args.speculate <= 4 or (args.speculate and args.kv_cache != "paged"):
            parser.error("--speculate must be 0–4 and requires --kv-cache paged when enabled")
        max_pages = args.batch_size * (MAX_CONTEXT // PAGE_SIZE) + args.prefix_cache_pages
        if not 0 <= args.kv_capacity_pages <= max_pages:
            parser.error(f"--kv-capacity-pages must be between 0 and {max_pages}")
        if args.kv_capacity_pages and (
            args.kv_cache != "paged" or args.model_impl != "native"
            or args.speculate or args.cuda_graphs
        ):
            parser.error("--kv-capacity-pages requires native paged KV with speculation and "
                         "CUDA Graphs off")
        if args.kv_attention == "metal-direct" and (
            args.model_impl != "native" or args.kv_cache != "paged"
            or args.device not in {"auto", "mps"}
            or args.dtype not in {"auto", "float16"} or args.kv_gather != "copy"
            or args.speculate or args.cuda_graphs
        ):
            parser.error("--kv-attention metal-direct requires native paged FP16 MPS decode "
                         "with copy gather, speculation off and CUDA Graphs off")
        if args.mixed_prefill and (
            not args.prefill_chunk_size or args.speculate or args.cuda_graphs
        ):
            parser.error("--mixed-prefill requires chunking with speculation and CUDA Graphs off")
        if args.cuda_graphs and (
            args.batch_size == 1 or args.device.split(":", 1)[0] != "cuda"
        ):
            parser.error("--cuda-graphs requires --device cuda and --batch-size of at least 2")
        config = ServerConfig(
            host=args.host,
            port=args.port,
            model_id=args.model_id,
            log_level=args.log_level,
            device=args.device,
            dtype=args.dtype,
            metrics_path=args.metrics_path,
            batch_size=args.batch_size,
            queue_size=args.queue_size,
            kv_cache=args.kv_cache,
            kv_gather=args.kv_gather,
            kv_attention=args.kv_attention,
            speculate=args.speculate,
            cuda_graphs=args.cuda_graphs,
            model_impl=args.model_impl,
            prefix_cache_pages=args.prefix_cache_pages,
            prefill_chunk_size=args.prefill_chunk_size,
            mixed_prefill=args.mixed_prefill,
            kv_capacity_pages=args.kv_capacity_pages,
        )
        uvicorn.run(
            create_app(config),
            host=config.host,
            port=config.port,
            log_level=config.log_level,
        )
    if args.command == "generate":
        runtime = QwenRuntime(
            ModelConfig(model_id=args.model_id, device=args.device, dtype=args.dtype)
        )
        result = runtime.generate(
            GenerationRequest(
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        )
        print(result.text)


if __name__ == "__main__":
    main()


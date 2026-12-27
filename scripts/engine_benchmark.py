"""Diagnose greedy token parity and measure the Inferix engine without HTTP."""

import argparse
import json
from functools import partial
from pathlib import Path
from statistics import median
from threading import Event, Lock
from time import perf_counter

from benchmark_prompts import PROMPTS
from transformers import LogitsProcessor

from inferix.batching import MAX_CONTEXT, BatchedRuntime
from inferix.config import ModelConfig
from inferix.paged_cache import PagePool
from inferix.runtime import GenerationRequest, QwenRuntime


class TopTwo(LogitsProcessor):
    """Retain the two leading candidates before greedy selection."""

    def __init__(self):
        self.steps = []

    def __call__(self, input_ids, scores):
        values, ids = scores[0].float().topk(2)
        leading = values.tolist()
        self.steps.append(
            {"ids": ids.tolist(), "logits": leading, "margin": leading[0] - leading[1]}
        )
        return scores


class InstrumentedRuntime(BatchedRuntime):
    def __init__(self, reference, batch_size, queue_size, *, paged):
        super().__init__(reference.config, batch_size, queue_size, paged=paged)
        self._model = reference._model
        self._tokenizer = reference._tokenizer
        self._device = reference._device
        self._inference_context = reference._inference_context
        self.inputs = {}
        self.traced_request = None
        self.trace = TopTwo()
        self.token_ids = []
        self.profile = None
        self.memory_samples = []
        self.step_lock = Lock()

    def _encode(self, request):
        if id(request) in self.inputs:
            return {"input_ids": self.inputs[id(request)]}
        return super()._encode(request)

    def _append(self, sequence, logits):
        traced = sequence.request is self.traced_request
        if traced:
            self.trace(None, logits.unsqueeze(0))
        remaining = super()._append(sequence, logits)
        if traced:
            self.token_ids.append(sequence.tokens[-1])
        return remaining

    def _timed(self, name, call):
        if self.profile is None:
            return call()
        synchronize(self._device)
        start = perf_counter()
        result = call()
        synchronize(self._device)
        self.profile[name] += (perf_counter() - start) * 1000
        if self._device == "mps":
            import torch

            self.memory_samples.append(torch.mps.current_allocated_memory())
        return result

    def _prefill(self, sequence):
        with self.step_lock:
            return self._timed("prefill_ms", partial(super()._prefill, sequence))

    def _decode(self, active):
        with self.step_lock:
            return self._timed("decode_ms", partial(super()._decode, active))

    def _pack_cache(self, active, lengths):
        return self._timed("kv_pack_ms", partial(super()._pack_cache, active, lengths))


def synchronize(device):
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device == "mps":
        torch.mps.synchronize()


def run_batch(runtime, requests, *, profile=False):
    import torch

    runtime.profile = dict(prefill_ms=0.0, decode_ms=0.0, kv_pack_ms=0.0) if profile else None
    runtime.memory_samples = []
    device = runtime._device
    gate = Event()
    futures = []
    try:
        for index, request in enumerate(requests):
            futures.append(runtime.submit(request, gate.wait if index == 0 else lambda: None))
        synchronize(device)
        if profile and device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        if profile and device == "mps":
            runtime.memory_samples.append(torch.mps.current_allocated_memory())
        start = perf_counter()
    finally:
        gate.set()
    results = [future.result() for future in futures]
    # A result can be published before the worker finishes recording its step.
    with runtime.step_lock:
        pass
    synchronize(device)
    wall_seconds = perf_counter() - start
    tokens = sum(result.generated_tokens for result in results)
    report = {
        "wall_ms": wall_seconds * 1000, "output_tokens": tokens, "tokens_s": tokens / wall_seconds
    }
    if profile:
        report.update(runtime.profile)
        if device.startswith("cuda"):
            report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        elif device == "mps":
            report["mps_observed_allocated_bytes"] = max(runtime.memory_samples)
        if runtime.page_pool is not None:
            report["page_pool"] = runtime.page_pool.stats()
    return report


def first_difference(reference_ids, actual_ids, reference_steps, actual_steps):
    for index in range(max(len(reference_ids), len(actual_ids))):
        expected = reference_ids[index] if index < len(reference_ids) else None
        actual = actual_ids[index] if index < len(actual_ids) else None
        if expected != actual:
            return {
                "output_token": index + 1,
                "reference_id": expected,
                "actual_id": actual,
                "reference_top_two": reference_steps[index] if expected is not None else None,
                "actual_top_two": actual_steps[index] if actual is not None else None,
            }
    return None


def parity(reference, args):
    from transformers import LogitsProcessorList

    index = args.case - 1
    start = max(0, min(index - 1, len(PROMPTS) - args.batch_size))
    workload = PROMPTS[start : start + args.batch_size]
    requests = [
        GenerationRequest(prompt, max_new_tokens=limit, temperature=0) for limit, prompt in workload
    ]
    target = requests[index - start]
    trace = TopTwo()
    with reference._inference_context():
        encoded = reference._encode(target)
        prompt_tokens = encoded["input_ids"].shape[-1]
        result = reference._model.generate(
            **encoded,
            **reference._generation_options(target),
            logits_processor=LogitsProcessorList([trace]),
        )
        expected = result[0, prompt_tokens:].tolist()
    report = {"case": args.case, "prompt_tokens": prompt_tokens, "runs": []}
    for name, paged, group in (
        ("dense_single", False, [target]),
        ("dense_mixed", False, requests),
        ("paged_mixed", True, requests),
    ):
        runtime = InstrumentedRuntime(reference, args.batch_size, len(group), paged=paged)
        try:
            runtime.traced_request = target
            run_batch(runtime, group)
            difference = first_difference(
                expected, runtime.token_ids, trace.steps, runtime.trace.steps
            )
            report["runs"].append(
                {"mode": name, "reference_tokens": len(expected), "tokens": len(runtime.token_ids),
                 "first_difference": difference}
            )
        finally:
            runtime.close()
    return report


def benchmark(reference, args):
    import torch

    runtimes = {
        name: InstrumentedRuntime(reference, args.batch_size, args.requests, paged=paged)
        for name, paged in (("dense", False), ("paged", True))
    }
    generator = torch.Generator().manual_seed(42)
    original_eos = reference._model.generation_config.eos_token_id
    reference._model.generation_config.eos_token_id = None
    sweep = []
    try:
        for length in args.prompt_lengths:
            requests = [
                GenerationRequest(
                    "Synthetic prompt", max_new_tokens=args.output_tokens, temperature=0
                )
                for _ in range(args.requests)
            ]
            lengths = [max(1, length * (4 - index % 4) // 4) for index in range(args.requests)]
            inputs = {
                id(request): torch.randint(
                    0, reference._model.config.vocab_size, (1, size), generator=generator
                ).to(reference._device)
                for request, size in zip(requests, lengths)
            }
            for runtime in runtimes.values():
                runtime.inputs = inputs
                run_batch(runtime, requests)
            histories = {name: [] for name in runtimes}
            for repeat in range(args.repeats):
                order = ("dense", "paged") if repeat % 2 == 0 else ("paged", "dense")
                for name in order:
                    histories[name].append(run_batch(runtimes[name], requests))
            modes = {}
            # Measure dense memory without the other backend's idle page tensors.
            pool = runtimes["paged"].page_pool
            page_size, capacity = pool.page_size, pool.capacity
            del pool
            runtimes["paged"].page_pool = PagePool(page_size, capacity)
            for name, runtime in runtimes.items():
                modes[name] = {
                    "median_tokens_s": median(row["tokens_s"] for row in histories[name]),
                    "runs": histories[name],
                    "profile": run_batch(runtime, requests, profile=True),
                }
            sweep.append({"prompt_lengths": lengths, "modes": modes})
            print(
                f"Up to {length} prompt tokens: dense {modes['dense']['median_tokens_s']:.2f}, "
                f"paged {modes['paged']['median_tokens_s']:.2f} output tokens/s",
                flush=True,
            )
    finally:
        reference._model.generation_config.eos_token_id = original_eos
        for runtime in runtimes.values():
            runtime.close()
    return {"batch_size": args.batch_size, "output_tokens_per_request": args.output_tokens,
            "requests": args.requests, "sweep": sweep}


def main():
    import torch
    import transformers

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--dtype", default="auto", choices=("auto", "float16", "bfloat16", "float32")
    )
    parser.add_argument("--model-id", default=ModelConfig.model_id)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("parity").add_argument("--case", type=int, default=18)
    sweep = modes.add_parser("sweep")
    sweep.add_argument("--prompt-lengths", type=int, nargs="+", default=[32, 128, 512])
    sweep.add_argument("--output-tokens", type=int, default=24)
    sweep.add_argument("--requests", type=int, default=8)
    sweep.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not 2 <= args.batch_size <= 8:
        parser.error("--batch-size must be between 2 and 8")
    if args.mode == "parity" and not 1 <= args.case <= len(PROMPTS):
        parser.error(f"--case must be between 1 and {len(PROMPTS)}")
    if args.mode == "sweep" and (
        min(args.prompt_lengths) < 1 or args.output_tokens < 2 or args.repeats < 1
        or args.requests < args.batch_size
        or max(args.prompt_lengths) + args.output_tokens > MAX_CONTEXT
    ):
        parser.error("Use positive lengths/repeats, >=2 output tokens and at least one full batch")
    if args.output and args.output.exists():
        parser.error("Output already exists. Choose a new path.")
    runtime = QwenRuntime(ModelConfig(model_id=args.model_id, device=args.device, dtype=args.dtype))
    runtime.load()
    report = {
        "model": args.model_id,
        "model_revision": getattr(runtime._model.config, "_commit_hash", None),
        "device": runtime._device,
        "dtype": str(runtime._model.dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "mode": args.mode,
        "result": parity(runtime, args) if args.mode == "parity" else benchmark(runtime, args),
    }
    content = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(content + "\n")
        print(f"Saved {args.output}")
    else:
        print(content)


if __name__ == "__main__":
    main()

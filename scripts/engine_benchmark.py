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

from inferix.config import ModelConfig
from inferix.engine.batching import MAX_CONTEXT, BatchedRuntime
from inferix.engine.runtime import GenerationRequest, QwenRuntime

PHASES = ("prefill_ms", "decode_ms", "kv_pack_ms", "kv_writeback_ms")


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
    def __init__(self, reference, batch_size, queue_size, *, paged, indexed_gather=False,
                 speculate=0, direct_attention=False):
        super().__init__(
            reference.config, batch_size, queue_size, paged=paged, indexed_gather=indexed_gather,
            speculate=speculate, direct_attention=direct_attention,
        )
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
        self.profile_tokens = {}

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

    def _release(self, sequence):
        if self.profile is not None:
            self.profile_tokens[id(sequence.request)] = sequence.tokens.copy()
        super()._release(sequence)

    def _writeback_cache(self, layers, continuing, cache_width):
        if self.profile is not None:
            bytes_per_token = sum(
                tensor.shape[1] * tensor.shape[-1] * tensor.element_size()
                for layer in layers
                for tensor in (layer.keys, layer.values)
            )
            tokens = (
                sum(length + count for _, _, length, count in continuing)
                if self.page_pool is None
                else sum(count for _, _, _, count in continuing)
            )
            self.profile["kv_writeback_bytes"] += tokens * bytes_per_token
            self.profile["kv_writeback_steps"] += 1
        return self._timed(
            "kv_writeback_ms", partial(super()._writeback_cache, layers, continuing, cache_width)
        )


def synchronize(device):
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    elif device == "mps":
        torch.mps.synchronize()


def run_batch(runtime, requests, *, profile=False):
    import torch

    runtime.profile = (
        dict.fromkeys(PHASES, 0.0) | {"kv_writeback_bytes": 0, "kv_writeback_steps": 0}
        if profile else None
    )
    runtime.memory_samples = []
    runtime.profile_tokens = {}
    stats_before = runtime.speculation_stats.copy()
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
        report["generated_token_ids"] = [
            runtime.profile_tokens[id(request)] for request in requests
        ]
        if device.startswith("cuda"):
            report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        elif device == "mps":
            report["mps_observed_allocated_bytes"] = max(runtime.memory_samples)
        if runtime.page_pool is not None:
            report["page_pool"] = runtime.page_pool.stats()
    if runtime.speculate:
        report["speculation"] = {
            key: value - stats_before[key] for key, value in runtime.speculation_stats.items()
        }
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
        ("indexed_mixed", True, requests),
    ):
        runtime = InstrumentedRuntime(
            reference, args.batch_size, len(group),
            paged=paged, indexed_gather=name == "indexed_mixed",
        )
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


def prompt_lengths(max_length, requests):
    return [max(1, max_length * (4 - index % 4) // 4) for index in range(requests)]


def sweep_config(args):
    return {
        "batch_size": args.batch_size,
        "output_tokens_per_request": args.output_tokens,
        "requests": args.requests,
        "workload": args.workload,
    }


def verify_baseline(baseline, metadata, args):
    if any(baseline.get(key) != value for key, value in metadata.items()):
        raise ValueError("Baseline must match model revision, device, dtype, and library versions")
    result = baseline["result"]
    if any(
        result.get(key, "random" if key == "workload" else None) != value
        for key, value in sweep_config(args).items()
    ):
        raise ValueError("Baseline must match batch size, request count, output length and input")
    workload = [point["prompt_lengths"] for point in result["sweep"]]
    if workload != [prompt_lengths(length, args.requests) for length in args.prompt_lengths]:
        raise ValueError("Baseline must have the same prompt length sweep")


def benchmark(reference, args, baseline):
    import torch

    paired = args.compare_gathers or args.compare_speculation or args.compare_direct_attention
    arms = (("paged", True),) if paired else (("dense", False), ("paged", True))
    runtimes = {
        name: InstrumentedRuntime(reference, args.batch_size, args.requests, paged=paged)
        for name, paged in arms
    }
    if args.compare_gathers:
        runtimes["paged_indexed"] = InstrumentedRuntime(
            reference, args.batch_size, args.requests, paged=True, indexed_gather=True
        )
    if args.compare_direct_attention:
        runtimes["paged_metal_direct"] = InstrumentedRuntime(
            reference, args.batch_size, args.requests, paged=True, direct_attention=True
        )
    if args.compare_speculation:
        runtimes["paged_speculative"] = InstrumentedRuntime(
            reference, args.batch_size, args.requests, paged=True, speculate=args.draft_tokens
        )
    order = tuple(runtimes)
    generator = torch.Generator().manual_seed(42)
    original_eos = reference._model.generation_config.eos_token_id
    reference._model.generation_config.eos_token_id = None
    sweep = []
    try:
        for point, length in enumerate(args.prompt_lengths):
            requests = [
                GenerationRequest(
                    "Synthetic prompt", max_new_tokens=args.output_tokens, temperature=0
                )
                for _ in range(args.requests)
            ]
            lengths = prompt_lengths(length, args.requests)
            inputs = {
                id(request): torch.randint(
                    0, reference._model.config.vocab_size, (1, size), generator=generator
                ).to(reference._device)
                for request, size in zip(requests, lengths)
            }
            if args.workload == "repeated":
                phrase = reference._tokenizer.encode(
                    " red green blue yellow\n", add_special_tokens=False
                )
                inputs = {
                    id(request): torch.tensor(
                        [[phrase[i % len(phrase)] for i in range(-size, 0)]],
                        device=reference._device,
                    )
                    for request, size in zip(requests, lengths)
                }
            for runtime in runtimes.values():
                runtime.inputs = inputs
                run_batch(runtime, requests)
            histories = {name: [] for name in runtimes}
            for repeat in range(args.repeats):
                for name in order[repeat % len(order) :] + order[: repeat % len(order)]:
                    histories[name].append(run_batch(runtimes[name], requests))
            profiles = {name: [] for name in runtimes}
            for repeat in range(args.repeats):
                for name in order[repeat % len(order) :] + order[: repeat % len(order)]:
                    for other, runtime in runtimes.items():
                        pool = runtime.page_pool
                        if other != name and pool is not None and pool.stats()["reserved_pages"]:
                            runtime.page_pool = type(pool)(pool.page_size, pool.capacity)
                    pager = runtimes[name]
                    pool = pager.page_pool
                    if pool is not None and not pool.stats()["reserved_pages"]:
                        run_batch(pager, requests)
                    profiles[name].append(run_batch(runtimes[name], requests, profile=True))
            modes = {}
            for name, runs in histories.items():
                rate = median(row["tokens_s"] for row in runs)
                modes[name] = {
                    "median_tokens_s": rate,
                    "runs": runs,
                    "profile_runs": profiles[name],
                    "median_profile_ms": {
                        phase: median(row[phase] for row in profiles[name]) for phase in PHASES
                    },
                }
                if name == "paged_indexed":
                    modes[name]["gather_implementation"] = "per_layer_index_select"
                if name in {"paged_speculative", "paged_metal_direct"}:
                    if name == "paged_speculative":
                        modes[name]["draft_tokens"] = args.draft_tokens
                    modes[name]["exact_requests_per_profile"] = [
                        sum(a == b for a, b in zip(
                            eager["generated_token_ids"], candidate["generated_token_ids"]
                        ))
                        for eager, candidate in zip(profiles["paged"], profiles[name])
                    ]
                if baseline is not None:
                    prior_modes = baseline["result"]["sweep"][point]["modes"]
                    prior_name = name if name in prior_modes else "paged"
                    prior = prior_modes[prior_name]["median_tokens_s"]
                    modes[name]["baseline_mode"] = prior_name
                    modes[name]["baseline_tokens_s"] = prior
                    modes[name]["change_vs_baseline_pct"] = (rate / prior - 1) * 100
            sweep.append({"prompt_lengths": lengths, "modes": modes})
            print(f"Up to {length} prompt tokens:", flush=True)
            for name, mode in modes.items():
                writeback = mode["median_profile_ms"]["kv_writeback_ms"]
                gather = mode["median_profile_ms"]["kv_pack_ms"]
                prior = mode.get("change_vs_baseline_pct")
                delta = f", {prior:+.1f}% vs saved baseline" if prior is not None else ""
                parity_counts = mode.get("exact_requests_per_profile")
                parity_note = (
                    f", {sum(parity_counts)}/{args.requests * len(parity_counts)} exact replies"
                    if parity_counts is not None else ""
                )
                print(
                    f"  {name}: {mode['median_tokens_s']:.2f} output tokens/s{delta}, "
                    f"{gather:.1f} ms gather, {writeback:.1f} ms writeback{parity_note}",
                    flush=True,
                )
    finally:
        reference._model.generation_config.eos_token_id = original_eos
        for runtime in runtimes.values():
            runtime.close()
    return {**sweep_config(args), "sweep": sweep}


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
    sweep.add_argument("--baseline", type=Path, help="Compare with a saved engine sweep JSON.")
    comparison = sweep.add_mutually_exclusive_group()
    comparison.add_argument("--compare-gathers", action="store_true", help="Compare KV gather.")
    comparison.add_argument(
        "--compare-direct-attention", action="store_true", help="Compare native Metal direct KV.",
    )
    comparison.add_argument("--compare-speculation", action="store_true", help="Compare lookup.")
    sweep.add_argument("--draft-tokens", type=int, choices=range(1, 5), default=3)
    sweep.add_argument("--workload", choices=("random", "repeated"), default="random")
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
    direct = args.mode == "sweep" and args.compare_direct_attention
    if direct and (args.device != "mps" or args.dtype not in {"auto", "float16"} or args.baseline):
        parser.error("Direct attention comparison requires FP16 MPS and a same-run baseline")
    runtime = QwenRuntime(ModelConfig(
        model_id=args.model_id, device=args.device, dtype=args.dtype,
        model_impl="native" if direct else "transformers",
    ))
    runtime.load()
    report = {
        "model": args.model_id,
        "model_revision": getattr(runtime._model.config, "_commit_hash", None),
        "device": runtime._device,
        "dtype": str(runtime._model.dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "mode": args.mode,
    }
    if direct:
        report["model_impl"] = "native"
    baseline = None
    if args.mode == "sweep" and args.baseline:
        try:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            verify_baseline(baseline, report, args)
        except (OSError, TypeError, KeyError, ValueError) as error:
            parser.error(f"Cannot compare engine baseline: {error}")
    report["result"] = (
        parity(runtime, args) if args.mode == "parity" else benchmark(runtime, args, baseline)
    )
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

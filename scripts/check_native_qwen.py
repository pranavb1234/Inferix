"""Compare native and Transformers logits on the same Qwen3 checkpoint."""

import argparse
import gc
import json
from dataclasses import replace
from pathlib import Path

import torch

from inferix.config import ModelConfig
from inferix.engine.runtime import QwenRuntime


def cases(tokenizer):
    prompts = [
        tokenizer.encode("Explain why an inference engine caches attention keys and values."),
        tokenizer.encode("Say hello."),
    ]
    width = max(map(len, prompts))
    ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts])
    mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts])
    continuation = tokenizer.encode(" First, the answer depends", add_special_tokens=False)[:3]
    return ids, mask, torch.tensor([continuation] * len(prompts))


def collect(runtime, inputs, *, reference=False):
    ids, padding, continuation = (tensor.to(runtime._device) for tensor in inputs)
    model = runtime._model
    scores = {}
    with torch.inference_mode():
        plain = model(input_ids=ids[:1], use_cache=False)
        scores["unpadded_prefill"] = plain.logits[0].float().cpu()
        positions = (padding.cumsum(-1) - 1).clamp_min(0)
        prefill_mask = padding
        if reference:
            # Fully masked pad query rows can make Metal SDPA return NaNs.
            # Give only those unused rows a valid key for the reference run.
            columns = torch.arange(ids.shape[1], device=ids.device)
            valid = (columns <= columns[:, None])[None, None] & padding[:, None, None, :].bool()
            prefill_mask = valid | (~valid.any(dim=-1, keepdim=True)
                                    & (columns == columns[:, None])[None, None])
        prefill = model(
            input_ids=ids, attention_mask=prefill_mask, position_ids=positions, use_cache=True
        )
        scores["mixed_length_prefill"] = prefill.logits[padding.bool()].float().cpu()
        cache = prefill.past_key_values
        lengths = padding.sum(dim=1, keepdim=True)
        cached_rows = []
        for i in range(continuation.shape[1]):
            padding = torch.cat((padding, torch.ones_like(padding[:, :1])), dim=1)
            output = model(
                input_ids=continuation[:, i : i + 1],
                attention_mask=padding,
                position_ids=lengths + i,
                past_key_values=cache,
                use_cache=True,
            )
            cache = output.past_key_values
            cached_rows.append(output.logits[:, 0].float().cpu())
        scores["mixed_length_cached_decode"] = torch.cat(cached_rows)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=ModelConfig.model_id)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("auto", "float16", "float32"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new path")

    cfg = ModelConfig(model_id=args.model_id, device=args.device, dtype=args.dtype)
    reference = QwenRuntime(cfg)
    reference.load()
    inputs = cases(reference._tokenizer)
    device = reference._device
    dtype = reference._model.dtype
    revision = reference._model.config._commit_hash
    want = collect(reference, inputs, reference=True)
    del reference
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()

    native = QwenRuntime(replace(cfg, model_impl="native"))
    native.load()
    native_revision = native._model.config._commit_hash
    if native_revision and revision and native_revision != revision:
        raise RuntimeError("Transformers and native resolved different checkpoint revisions")
    got = collect(native, inputs)
    tolerance = 0.0625 if dtype == torch.float16 else 0.0005
    report = {
        "model": cfg.model_id, "model_revision": revision, "device": device,
        "dtype": str(dtype), "absolute_tolerance": tolerance, "cases": {},
    }
    for name, expected in want.items():
        observed = got[name]
        error = (expected - observed).abs()
        finite = bool(torch.isfinite(error).all())
        top1 = (expected.argmax(dim=-1) == observed.argmax(dim=-1)).sum().item()
        report["cases"][name] = {
            "max_abs_logit_difference": error.max().item() if finite else None,
            "mean_abs_logit_difference": error.mean().item() if finite else None,
            "reference_nonfinite": (~torch.isfinite(expected)).sum().item(),
            "native_nonfinite": (~torch.isfinite(observed)).sum().item(),
            "top1_matches": top1,
            "positions": expected.shape[0],
            "within_tolerance": bool((error <= tolerance).all()),
        }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(text + "\n")
    print(text, flush=True)
    if not all(raw["within_tolerance"] for raw in report["cases"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

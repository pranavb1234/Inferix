"""Captures and replays fixed-shape Qwen3 decode steps with CUDA Graphs."""

import logging
from typing import Any

LOGGER = logging.getLogger(__name__)
GRAPH_CONTEXT = 256


def require_cuda(device: str) -> None:
    import torch

    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("CUDA Graph decode requires an available NVIDIA CUDA device")
    if target.index is not None and target.index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device {device} is unavailable")


class DecodeBuffers:
    """Stable inputs for one full decode batch and a fixed KV width."""

    def __init__(self, cache: Any, width: int) -> None:
        import torch

        self.width = width
        self.staged_width = 0
        example = cache.layers[0].keys
        shape = (*example.shape[:-2], width, example.shape[-1])
        self.layers = [
            (layer.keys.new_zeros(shape), layer.values.new_zeros(shape)) for layer in cache.layers
        ]
        batch_size = shape[0]
        self.tokens = torch.empty((batch_size, 1), dtype=torch.long, device=example.device)
        self.positions = torch.empty_like(self.tokens)
        self.columns = torch.arange(width + 1, device=example.device)
        self.mask = example.new_empty((batch_size, 1, 1, width + 1))

    def stage(self, tokens: Any, positions: Any, cache: Any) -> None:
        self.tokens.copy_(tokens)
        self.positions.copy_(positions)
        length = cache.layers[0].keys.shape[-2]
        padding = self.width - length
        for (keys, values), layer in zip(self.layers, cache.layers):
            if length < self.staged_width:
                old_padding = self.width - self.staged_width
                keys[..., old_padding:padding, :].zero_()
                values[..., old_padding:padding, :].zero_()
            keys[..., padding:, :].copy_(layer.keys)
            values[..., padding:, :].copy_(layer.values)
        self.staged_width = length
        masked = self.columns < self.width - self.positions
        self.mask.zero_().masked_fill_(masked[:, None, None, :], float("-inf"))

    def forward(self, model: Any) -> Any:
        from transformers import DynamicCache

        # Use a fresh cache wrapper each time Python runs forward. Captured
        # kernels always read the stable tensors above and write to fixed outputs.
        cache = DynamicCache()
        for index, (keys, values) in enumerate(self.layers):
            cache.update(keys, values, index)
        return model(
            input_ids=self.tokens,
            attention_mask=self.mask,
            position_ids=self.positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )


class CudaDecode:
    def __init__(self, batch_size: int, width: int = GRAPH_CONTEXT) -> None:
        self.batch_size = batch_size
        self.width = width
        self.buffers = None
        self.graph = None
        self.output = None
        self.capture_failures = 0
        self.replays = 0
        self.eager_steps = 0

    def run(self, model: Any, tokens: Any, positions: Any, cache: Any) -> Any:
        """Return replay output or None when this step should run eagerly."""
        import torch

        if (
            self.capture_failures
            or tokens.shape[0] != self.batch_size
            or cache.layers[0].keys.shape[-2] > self.width
        ):
            self.eager_steps += 1
            return None
        if self.graph is None:
            try:
                self._capture(model, tokens, positions, cache)
            except RuntimeError as error:
                self.capture_failures += 1
                self.eager_steps += 1
                LOGGER.warning("CUDA Graph capture failed; using eager decode: %s", error)
                return None
        else:
            self.buffers.stage(tokens, positions, cache)
        # Capture records work but does not execute it. Replay even on the first call.
        with torch.cuda.device(tokens.device):
            self.graph.replay()
        self.replays += 1
        return self.output

    def _capture(self, model: Any, tokens: Any, positions: Any, cache: Any) -> None:
        import torch

        with torch.cuda.device(tokens.device):
            buffers = DecodeBuffers(cache, self.width)
            buffers.stage(tokens, positions, cache)
            current = torch.cuda.current_stream()
            side = torch.cuda.Stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                for _ in range(3):
                    buffers.forward(model)
            current.wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
                output = buffers.forward(model)
        self.buffers, self.graph, self.output = buffers, graph, output

    def stats(self) -> dict[str, int]:
        return {
            "graph_batch_size": self.batch_size,
            "graph_context_tokens": self.width,
            "replays": self.replays,
            "eager_steps": self.eager_steps,
            "capture_failures": self.capture_failures,
        }

"""Continuous batching with per-request KV caches for the Qwen3 reference model."""

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Thread
from typing import Any

from inferix.runtime import GenerationRequest, GenerationResult, QwenRuntime


class QueueFull(RuntimeError):
    """The inference queue cannot accept more requests."""


@dataclass
class Sequence:
    request: GenerationRequest
    future: Future
    on_start: Callable[[], None]
    prompt_tokens: int = 0
    tokens: list[int] = field(default_factory=list)
    cache: Any = None

    @property
    def cached_tokens(self) -> int:
        return self.prompt_tokens + len(self.tokens) - 1


class BatchedRuntime(QwenRuntime):
    """One model worker admits requests between successive batched decode steps."""

    def __init__(self, config, batch_size: int, queue_size: int) -> None:
        super().__init__(config)
        self.batch_size = batch_size
        self.pending: Queue = Queue(maxsize=queue_size)
        self.worker = Thread(target=self._run, daemon=True, name="inferix-batching")
        self.worker.start()

    def submit(self, request: GenerationRequest, on_start: Callable[[], None]) -> Future:
        sequence = Sequence(request, Future(), on_start)
        try:
            self.pending.put_nowait(sequence)
        except Full as error:
            raise QueueFull("Inference queue is full") from error
        return sequence.future

    def close(self) -> None:
        self.pending.put(None)
        self.worker.join()

    def _run(self) -> None:
        active = []
        while True:
            if len(active) < self.batch_size:
                try:
                    sequence = self.pending.get(block=not active, timeout=None)
                except Empty:
                    sequence = False
                if sequence is None:
                    for item in active:
                        item.future.set_exception(RuntimeError("Inference worker is shutting down"))
                    return
                if sequence and sequence.future.set_running_or_notify_cancel():
                    try:
                        sequence.on_start()
                        self.load()
                        with self._inference_context():
                            if self._prefill(sequence):
                                active.append(sequence)
                    except Exception as error:
                        sequence.future.set_exception(error)
            if active:
                try:
                    with self._inference_context():
                        active = self._decode(active)
                except Exception as error:
                    for item in active:
                        if not item.future.done():
                            item.future.set_exception(error)
                    active = []

    def _prefill(self, sequence: Sequence) -> bool:
        encoded = self._encode(sequence.request)
        sequence.prompt_tokens = int(encoded["input_ids"].shape[-1])
        if sequence.prompt_tokens + sequence.request.max_new_tokens > 4096:
            raise ValueError("Batched requests allow up to 4096 prompt and output tokens combined")
        output = self._model(**encoded, use_cache=True, logits_to_keep=1)
        sequence.cache = output.past_key_values
        return self._append(sequence, output.logits[0, -1])

    def _decode(self, active: list[Sequence]) -> list[Sequence]:
        import torch
        from transformers import DynamicCache

        max_length = max(item.cached_tokens for item in active)
        cache = DynamicCache()
        # Left padding aligns the newest cached token in every row. Mask it out
        # and set each row's RoPE position to its true sequence length.
        for index in range(len(active[0].cache.layers)):
            keys, values = [], []
            for item in active:
                layer = item.cache.layers[index]
                padding = (0, 0, max_length - item.cached_tokens, 0)
                keys.append(torch.nn.functional.pad(layer.keys, padding))
                values.append(torch.nn.functional.pad(layer.values, padding))
            cache.update(torch.cat(keys), torch.cat(values), index)

        positions = torch.tensor([[item.cached_tokens] for item in active], device=self._device)
        columns = torch.arange(max_length + 1, device=self._device)
        output = self._model(
            input_ids=torch.tensor([[item.tokens[-1]] for item in active], device=self._device),
            attention_mask=(columns >= max_length - positions).long(),
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        remaining = []
        for row, item in enumerate(active):
            padding = max_length - item.cached_tokens
            if self._append(item, output.logits[row, -1]):
                item.cache = DynamicCache()
                for index, layer in enumerate(output.past_key_values.layers):
                    keys = layer.keys[row : row + 1, :, padding:, :].clone()
                    values = layer.values[row : row + 1, :, padding:, :].clone()
                    item.cache.update(keys, values, index)
                remaining.append(item)
        return remaining

    def _append(self, sequence: Sequence, logits: Any) -> bool:
        import torch
        from transformers import TopKLogitsWarper, TopPLogitsWarper

        config = self._model.generation_config
        request = sequence.request
        if request.temperature == 0:
            token = int(logits.argmax().item())
        else:
            scores = logits.float().unsqueeze(0) / request.temperature
            if config.top_k:
                scores = TopKLogitsWarper(config.top_k)(None, scores)
            if request.top_p < 1:
                scores = TopPLogitsWarper(request.top_p)(None, scores)
            token = int(torch.multinomial(scores.softmax(dim=-1), 1).item())
        sequence.tokens.append(token)
        eos = config.eos_token_id
        stopped = token in eos if isinstance(eos, (list, tuple)) else token == eos
        if not stopped and len(sequence.tokens) < request.max_new_tokens:
            return True
        sequence.future.set_result(
            GenerationResult(
                self._tokenizer.decode(sequence.tokens, skip_special_tokens=True),
                sequence.prompt_tokens,
                len(sequence.tokens),
                "length" if len(sequence.tokens) == request.max_new_tokens else "stop",
            )
        )
        return False

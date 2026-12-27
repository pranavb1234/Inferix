"""Continuous batching with per-request KV caches for the Qwen3 reference model."""

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Thread
from typing import Any

from inferix.cuda_decode import CudaDecode
from inferix.paged_cache import IndexedPagePool, PagePool
from inferix.runtime import GenerationRequest, GenerationResult, QwenRuntime

MAX_CONTEXT = 4096
PAGE_SIZE = 16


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
    pages: list[int] = field(default_factory=list)

    @property
    def cached_tokens(self) -> int:
        return self.prompt_tokens + len(self.tokens) - 1


class BatchedRuntime(QwenRuntime):
    """One model worker admits requests between successive batched decode steps."""

    def __init__(
        self,
        config,
        batch_size: int,
        queue_size: int,
        *,
        paged: bool = False,
        indexed_gather: bool = False,
        cuda_graphs: bool = False,
    ) -> None:
        super().__init__(config)
        self.batch_size = batch_size
        capacity = batch_size * (MAX_CONTEXT // PAGE_SIZE)
        pool_type = IndexedPagePool if indexed_gather else PagePool
        self.page_pool = pool_type(PAGE_SIZE, capacity) if paged else None
        self.cuda_decode = CudaDecode(batch_size) if cuda_graphs else None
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
                        self._release(item)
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
                        self._release(sequence)
                        sequence.future.set_exception(error)
            if active:
                try:
                    with self._inference_context():
                        active = self._decode(active)
                except Exception as error:
                    for item in active:
                        self._release(item)
                        if not item.future.done():
                            item.future.set_exception(error)
                    active = []

    def _prefill(self, sequence: Sequence) -> bool:
        encoded = self._encode(sequence.request)
        sequence.prompt_tokens = int(encoded["input_ids"].shape[-1])
        if sequence.prompt_tokens + sequence.request.max_new_tokens > MAX_CONTEXT:
            raise ValueError("Batched requests allow up to 4096 prompt and output tokens combined")
        output = self._model(**encoded, use_cache=True, logits_to_keep=1)
        if not self._append(sequence, output.logits[0, -1]):
            return False
        if self.page_pool is None:
            sequence.cache = output.past_key_values
        else:
            self.page_pool.write(
                sequence.pages, 0, output.past_key_values.layers, 0, sequence.prompt_tokens
            )
        return True

    def _pack_cache(self, active: list[Sequence], lengths: list[int]) -> Any:
        import torch
        from transformers import DynamicCache

        max_length = max(lengths)
        cache = DynamicCache()
        # Left padding aligns the newest cached token in every row. Mask it out
        # and set each row's RoPE position to its true sequence length.
        if self.page_pool is None:
            for index in range(len(active[0].cache.layers)):
                keys, values = [], []
                for item in active:
                    layer = item.cache.layers[index]
                    padding = (0, 0, max_length - item.cached_tokens, 0)
                    keys.append(torch.nn.functional.pad(layer.keys, padding))
                    values.append(torch.nn.functional.pad(layer.values, padding))
                cache.update(torch.cat(keys), torch.cat(values), index)
        else:
            tables = [item.pages for item in active]
            num_layers = self._model.config.num_hidden_layers
            layers = self.page_pool.pack_layers(tables, lengths, num_layers)
            for index, (keys, values) in enumerate(layers):
                cache.update(keys, values, index)
        return cache

    def _decode(self, active: list[Sequence]) -> list[Sequence]:
        import torch

        lengths = [item.cached_tokens for item in active]
        max_length = max(lengths)
        cache = self._pack_cache(active, lengths)
        positions = torch.tensor(lengths, device=self._device).unsqueeze(1)
        tokens = torch.tensor([[item.tokens[-1]] for item in active], device=self._device)
        output = (
            self.cuda_decode.run(self._model, tokens, positions, cache)
            if self.cuda_decode is not None
            else None
        )
        if output is None:
            columns = torch.arange(max_length + 1, device=self._device)
            output = self._model(
                input_ids=tokens,
                attention_mask=(columns >= max_length - positions).long(),
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        continuing = []
        for row, item in enumerate(active):
            if self._append(item, output.logits[row, -1]):
                continuing.append((row, item, lengths[row]))
        if continuing:
            self._writeback_cache(output.past_key_values.layers, continuing)
        return [item for _, item, _ in continuing]

    def _writeback_cache(self, layers: list, continuing: list[tuple[int, Sequence, int]]) -> None:
        from transformers import DynamicCache

        output_width = layers[0].keys.shape[-2] - 1
        for row, item, length in continuing:
            if self.page_pool is None:
                padding = output_width - length
                item.cache = DynamicCache()
                for index, layer in enumerate(layers):
                    keys = layer.keys[row : row + 1, :, padding:, :].clone()
                    values = layer.values[row : row + 1, :, padding:, :].clone()
                    item.cache.update(keys, values, index)
            else:
                self.page_pool.write(item.pages, length, layers, row, 1)

    def _release(self, sequence: Sequence) -> None:
        if self.page_pool is not None:
            self.page_pool.release(sequence.pages)
        sequence.cache = None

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
        self._release(sequence)
        sequence.future.set_result(
            GenerationResult(
                self._tokenizer.decode(sequence.tokens, skip_special_tokens=True),
                sequence.prompt_tokens,
                len(sequence.tokens),
                "length" if len(sequence.tokens) == request.max_new_tokens else "stop",
            )
        )
        return False

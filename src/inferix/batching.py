"""Continuous batching with per-request KV caches for the Qwen3 reference model."""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from queue import Empty
from threading import Condition, Event, Thread
from typing import Any, Optional

from inferix.cuda_decode import CudaDecode
from inferix.paged_cache import IndexedPagePool, PagePool
from inferix.prefix_cache import PrefixCache
from inferix.runtime import GenerationRequest, GenerationResult, QwenRuntime
from inferix.speculation import lookup_draft, verified_tokens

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
    prompt_ids: list[int] = field(default_factory=list)
    reused_prompt_tokens: int = 0
    prefill_inputs: Any = None
    prefill_offset: int = 0
    cancel_event: Optional[Event] = None
    on_text: Optional[Callable[[str], None]] = None
    streamer: Any = None

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    @property
    def cached_tokens(self) -> int:
        return self.prompt_tokens + len(self.tokens) - 1


class PendingSequences:
    """Bounded FIFO that can retire cancelled work even while all slots are busy."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.items: deque[Sequence] = deque()
        self.ready = Condition()
        self.closed = False

    def put(self, sequence: Sequence) -> None:
        with self.ready:
            if self.closed:
                raise RuntimeError("Inference worker is shutting down")
            if len(self.items) >= self.capacity:
                raise QueueFull("Inference queue is full")
            self.items.append(sequence)
            self.ready.notify()

    def take(self, block: bool) -> Optional[Sequence]:
        with self.ready:
            if block:
                self.ready.wait_for(lambda: self.items or self.closed)
            if self.items:
                return self.items.popleft()
            if self.closed:
                return None
            raise Empty

    def retire_cancelled(self) -> list[Sequence]:
        with self.ready:
            cancelled = []
            for _ in range(len(self.items)):
                item = self.items.popleft()
                if item.cancelled:
                    cancelled.append(item)
                else:
                    self.items.append(item)
            return cancelled

    def close(self) -> None:
        with self.ready:
            self.closed = True
            self.ready.notify()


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
        speculate: int = 0,
        prefix_cache_pages: int = 0,
        prefill_chunk_size: int = 0,
    ) -> None:
        super().__init__(config)
        self.batch_size = batch_size
        if not 0 <= prefix_cache_pages <= 256:
            raise ValueError("Prefix cache capacity must be between 0 and 256 pages")
        if prefix_cache_pages and (not paged or config.model_impl != "native"):
            raise ValueError("Prefix caching requires native Qwen3 with a paged KV cache")
        if not 0 <= prefill_chunk_size <= MAX_CONTEXT:
            raise ValueError("Prefill chunk size must be between 0 and 4096")
        if prefill_chunk_size and (not paged or config.model_impl != "native"):
            raise ValueError("Chunked prefill requires native Qwen3 with a paged KV cache")
        capacity = batch_size * (MAX_CONTEXT // PAGE_SIZE) + prefix_cache_pages
        pool_type = IndexedPagePool if indexed_gather else PagePool
        self.page_pool = pool_type(PAGE_SIZE, capacity) if paged else None
        self.prefix_cache = (
            PrefixCache(self.page_pool, prefix_cache_pages)
            if self.page_pool is not None and prefix_cache_pages else None
        )
        self.cuda_decode = CudaDecode(batch_size) if cuda_graphs else None
        self.speculate = speculate
        self.prefill_chunk_size = prefill_chunk_size
        self.prefill_stats = dict(
            chunks=0, intermediate_chunks=0, max_chunk_tokens=0, decode_steps_during_prefill=0
        )
        self.speculation_stats = dict(verification_steps=0, proposed_tokens=0, accepted_tokens=0)
        self.pending = PendingSequences(queue_size)
        self.worker = Thread(target=self._run, daemon=True, name="inferix-batching")
        self.worker.start()

    def submit(
        self,
        request: GenerationRequest,
        on_start: Callable[[], None],
        *,
        cancel_event: Optional[Event] = None,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> Future:
        sequence = Sequence(request, Future(), on_start, cancel_event=cancel_event, on_text=on_text)
        self.pending.put(sequence)
        return sequence.future

    def close(self) -> None:
        self.pending.close()
        self.worker.join()
        if self.prefix_cache is not None:
            self.prefix_cache.close()

    def _run(self) -> None:
        active = []
        prefilling: deque[Sequence] = deque()
        while True:
            for item in self.pending.retire_cancelled():
                if item.future.set_running_or_notify_cancel():
                    self._complete(item, "cancelled")
            alive = []
            for item in active:
                if item.cancelled:
                    self._complete(item, "cancelled")
                else:
                    alive.append(item)
            active = alive
            for _ in range(len(prefilling)):
                item = prefilling.popleft()
                if item.cancelled:
                    self._complete(item, "cancelled")
                else:
                    prefilling.append(item)
            if len(active) + len(prefilling) < self.batch_size:
                try:
                    sequence = self.pending.take(block=not active and not prefilling)
                except Empty:
                    sequence = False
                if sequence is None:
                    for item in (*active, *prefilling):
                        self._release(item)
                        item.future.set_exception(RuntimeError("Inference worker is shutting down"))
                    return
                if sequence and sequence.future.set_running_or_notify_cancel():
                    try:
                        if sequence.cancelled:
                            self._complete(sequence, "cancelled")
                            continue
                        sequence.on_start()
                        self.load()
                        if self.prefill_chunk_size:
                            prefilling.append(sequence)
                        else:
                            with self._inference_context():
                                if self._prefill(sequence):
                                    active.append(sequence)
                    except Exception as error:
                        self._release(sequence)
                        sequence.future.set_exception(error)
            if prefilling:
                item = prefilling.popleft()
                try:
                    with self._inference_context():
                        if self._prefill_chunk(item):
                            active.append(item)
                        elif not item.future.done():
                            prefilling.append(item)
                except Exception as error:
                    self._release(item)
                    item.future.set_exception(error)
            if active:
                try:
                    if prefilling:
                        self.prefill_stats["decode_steps_during_prefill"] += 1
                    with self._inference_context():
                        active = self._decode(active)
                except Exception as error:
                    for item in active:
                        self._release(item)
                        if not item.future.done():
                            item.future.set_exception(error)
                    active = []

    def _prefill(self, sequence: Sequence) -> bool:
        if sequence.cancelled:
            self._complete(sequence, "cancelled")
            return False
        encoded = self._prepare_prefill(sequence)
        if self.prefix_cache is not None:
            return self._prefill_with_prefix(sequence, encoded)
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

    def _prepare_prefill(self, sequence: Sequence) -> Any:
        encoded = self._encode(sequence.request)
        sequence.prompt_tokens = int(encoded["input_ids"].shape[-1])
        if sequence.prompt_tokens + sequence.request.max_new_tokens > MAX_CONTEXT:
            raise ValueError("Batched requests allow up to 4096 prompt and output tokens combined")
        if self.prefix_cache is not None or (self.speculate and sequence.request.temperature == 0):
            sequence.prompt_ids = encoded["input_ids"][0].tolist()
        if sequence.on_text is not None:
            from transformers import TextStreamer

            callback = sequence.on_text
            sequence.streamer = TextStreamer(self._tokenizer, skip_special_tokens=True)
            sequence.streamer.on_finalized_text = (
                lambda text, stream_end=False: callback(text) if text else None
            )
        return encoded

    def _acquire_prefix(self, sequence: Sequence) -> int:
        sequence.pages = self.prefix_cache.acquire(sequence.prompt_ids)
        reused = len(sequence.pages) * self.page_pool.page_size
        sequence.reused_prompt_tokens = reused
        return reused

    def _prefill_with_prefix(self, sequence: Sequence, encoded: Any) -> bool:
        reused = self._acquire_prefix(sequence)
        inputs = dict(encoded)
        if reused:
            inputs["input_ids"] = encoded["input_ids"][:, reused:]
            inputs["past_key_values"] = self._pack_cache([sequence], [reused])
        output = self._model(**inputs, use_cache=True, logits_to_keep=1)
        if not sequence.cancelled:
            self.page_pool.write(
                sequence.pages, reused, output.past_key_values.layers, 0,
                sequence.prompt_tokens - reused,
            )
            self.prefix_cache.remember(sequence.prompt_ids, sequence.pages)
        return self._append(sequence, output.logits[0, -1])

    def _prefill_chunk(self, sequence: Sequence) -> bool:
        if sequence.cancelled:
            self._complete(sequence, "cancelled")
            return False
        if sequence.prefill_inputs is None:
            sequence.prefill_inputs = self._prepare_prefill(sequence)
            if self.prefix_cache is not None:
                sequence.prefill_offset = self._acquire_prefix(sequence)
        start = sequence.prefill_offset
        end = min(start + self.prefill_chunk_size, sequence.prompt_tokens)
        final = end == sequence.prompt_tokens
        encoded = sequence.prefill_inputs
        padding = encoded.get("attention_mask")
        output = self._model(
            input_ids=encoded["input_ids"][:, start:end],
            attention_mask=padding[:, :end] if padding is not None else None,
            past_key_values=self._pack_cache([sequence], [start]) if start else None,
            use_cache=True,
            logits_to_keep=1,
            return_logits=final,
        )
        self.prefill_stats["chunks"] += 1
        self.prefill_stats["intermediate_chunks"] += not final
        self.prefill_stats["max_chunk_tokens"] = max(
            self.prefill_stats["max_chunk_tokens"], end - start
        )
        if sequence.cancelled:
            self._complete(sequence, "cancelled")
            return False
        self.page_pool.write(sequence.pages, start, output.past_key_values.layers, 0, end - start)
        sequence.prefill_offset = end
        if not final:
            return False
        sequence.prefill_inputs = None
        if self.prefix_cache is not None:
            self.prefix_cache.remember(sequence.prompt_ids, sequence.pages)
        return self._append(sequence, output.logits[0, -1])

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
        if self.speculate and all(item.request.temperature == 0 for item in active):
            drafts = [
                lookup_draft(
                    item.prompt_ids + item.tokens,
                    min(self.speculate, item.request.max_new_tokens - len(item.tokens) - 1),
                )
                for item in active
            ]
            if any(drafts):
                return self._verify_drafts(active, drafts)
        return self._decode_one(active)

    def _decode_one(self, active: list[Sequence]) -> list[Sequence]:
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
                continuing.append((row, item, lengths[row], 1))
        if continuing:
            output_end = output.past_key_values.layers[0].keys.shape[-2]
            self._writeback_cache(output.past_key_values.layers, continuing, output_end - 1)
        return [item for _, item, _, _ in continuing]

    def _verify_drafts(self, active: list[Sequence], drafts: list[list[int]]) -> list[Sequence]:
        import torch

        lengths = [item.cached_tokens for item in active]
        cache_width = max(lengths)
        query_width = 1 + max(map(len, drafts))
        cache = self._pack_cache(active, lengths)
        tokens = torch.tensor(
            [[item.tokens[-1], *draft, *([0] * (query_width - 1 - len(draft)))]
             for item, draft in zip(active, drafts)],
            device=self._device,
        )
        offsets = torch.arange(query_width, device=self._device)
        positions = torch.tensor(lengths, device=self._device).unsqueeze(1) + offsets
        columns = torch.arange(cache_width + query_width, device=self._device)
        valid = (
            (columns >= (cache_width - positions[:, :1]).unsqueeze(2))
            & (columns <= cache_width + offsets[:, None])
        )
        mask = torch.zeros(valid.shape, dtype=self._model.dtype, device=self._device)
        mask.masked_fill_(~valid, float("-inf"))
        output = self._model(
            input_ids=tokens,
            position_ids=positions,
            attention_mask=mask.unsqueeze(1),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=query_width,
        )
        self.speculation_stats["verification_steps"] += 1
        predictions = output.logits.argmax(dim=-1).tolist()
        continuing = []
        for row, (item, draft, predicted) in enumerate(zip(active, drafts, predictions)):
            selected, accepted = verified_tokens(draft, predicted)
            self.speculation_stats["proposed_tokens"] += len(draft)
            for index, token in enumerate(selected):
                if index < accepted:
                    self.speculation_stats["accepted_tokens"] += 1
                if not self._accept_token(item, token):
                    break
            else:
                continuing.append((row, item, lengths[row], len(selected)))
        if continuing:
            self._writeback_cache(output.past_key_values.layers, continuing, cache_width)
        return [item for _, item, _, _ in continuing]

    def _writeback_cache(
        self, layers: list, continuing: list[tuple[int, Sequence, int, int]], cache_width: int
    ) -> None:
        from transformers import DynamicCache

        for row, item, length, count in continuing:
            end = cache_width + count
            if self.page_pool is None:
                padding = cache_width - length
                item.cache = DynamicCache()
                for index, layer in enumerate(layers):
                    keys = layer.keys[row : row + 1, :, padding:end, :].clone()
                    values = layer.values[row : row + 1, :, padding:end, :].clone()
                    item.cache.update(keys, values, index)
            else:
                self.page_pool.write(item.pages, length, layers, row, count, source_end=end)

    def _release(self, sequence: Sequence) -> None:
        if self.page_pool is not None:
            self.page_pool.release(sequence.pages)
        sequence.cache = None
        sequence.prefill_inputs = None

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
        return self._accept_token(sequence, token)

    def _accept_token(self, sequence: Sequence, token: int) -> bool:
        if sequence.cancelled:
            self._complete(sequence, "cancelled")
            return False
        sequence.tokens.append(token)
        if sequence.streamer is not None:
            import torch

            sequence.streamer.put(torch.tensor([token]))
        config = self._model.generation_config
        request = sequence.request
        eos = config.eos_token_id
        stopped = token in eos if isinstance(eos, (list, tuple)) else token == eos
        if not stopped and len(sequence.tokens) < request.max_new_tokens:
            return True
        reason = "length" if len(sequence.tokens) == request.max_new_tokens else "stop"
        self._complete(sequence, reason)
        return False

    def _complete(self, sequence: Sequence, reason: str) -> None:
        self._release(sequence)
        if sequence.streamer is not None and reason != "cancelled":
            sequence.streamer.end()
        sequence.future.set_result(
            GenerationResult(
                self._tokenizer.decode(sequence.tokens, skip_special_tokens=True)
                if sequence.tokens and reason != "cancelled" else "",
                sequence.prompt_tokens,
                len(sequence.tokens),
                reason,
                cached_prompt_tokens=sequence.reused_prompt_tokens,
            )
        )

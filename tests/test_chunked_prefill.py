from concurrent.futures import Future
from threading import Event
from types import SimpleNamespace

import pytest

from inferix.batching import BatchedRuntime, Sequence
from inferix.config import ModelConfig
from inferix.runtime import GenerationRequest


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_chunked_native_prefill_matches_full_prompt_with_mid_page_boundary(device):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    from inferix.native_qwen3 import NativeQwen3

    cfg = transformers.Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, eos_token_id=None,
    )
    torch.manual_seed(11)
    model = NativeQwen3(cfg).to(device).eval()
    model.generation_config = transformers.GenerationConfig.from_model_config(cfg)
    runtimes = [
        BatchedRuntime(
            ModelConfig(model_impl="native"), batch_size=2, queue_size=2, paged=True,
            prefill_chunk_size=size,
        )
        for size in (0, 9)
    ]
    ids = torch.tensor([[1, 2, 3, 4] * 5 + [8]], device=device)
    for runtime in runtimes:
        runtime._model = model
        runtime._device = device
        runtime._tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids))
        runtime._encode = lambda _: {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    prefill_queries = []
    hook = model.register_forward_pre_hook(
        lambda _, __, kwargs: prefill_queries.append(
            (kwargs["input_ids"].shape[-1], kwargs.get("return_logits", True))
        ),
        with_kwargs=True,
    )
    try:
        replies = []
        with torch.inference_mode():
            for runtime in runtimes:
                request = GenerationRequest("example", max_new_tokens=3, temperature=0)
                seq = Sequence(request, Future(), lambda: None)
                if runtime.prefill_chunk_size:
                    assert runtime._prefill_chunk(seq) is False
                    assert not seq.tokens
                    assert runtime._prefill_chunk(seq) is False
                    assert not seq.tokens
                    assert runtime._prefill_chunk(seq) is True
                else:
                    assert runtime._prefill(seq)
                active = [seq]
                while active:
                    active = runtime._decode(active)
                replies.append(seq.future.result())
                assert runtime.page_pool.stats()["live_pages"] == 0
        assert replies[0] == replies[1]
        assert prefill_queries == [
            (21, True), (1, True), (1, True),
            (9, False), (9, False), (3, True), (1, True), (1, True),
        ]
        cancel = Event()
        seq = Sequence(
            GenerationRequest("cancel chunk"), Future(), lambda: None, cancel_event=cancel
        )
        with torch.inference_mode():
            chunked = runtimes[1]
            assert chunked._prefill_chunk(seq) is False
            assert chunked.page_pool.stats()["live_pages"] == 1
            cancel.set()
            assert chunked._prefill_chunk(seq) is False
            assert seq.future.result().finish_reason == "cancelled"
            assert chunked.page_pool.stats()["live_pages"] == 0
    finally:
        hook.remove()
        for runtime in runtimes:
            runtime.close()


def test_worker_decodes_short_request_while_long_prefill_is_incomplete():
    first_chunk = Event()
    resume = Event()
    steps = []

    class Backend(BatchedRuntime):
        def load(self):
            self._model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=None))
            self._tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids))

        def _prefill_chunk(self, sequence):
            prompt = sequence.request.prompt
            steps.append(f"{prompt}:prefill")
            sequence.prefill_offset += 1
            if prompt == "long":
                if sequence.prefill_offset == 1:
                    first_chunk.set()
                    assert resume.wait(5)
                if sequence.prefill_offset < 3:
                    return False
            return self._accept_token(sequence, 1)

        def _decode(self, active):
            steps.extend(f"{item.request.prompt}:decode" for item in active)
            return [item for item in active if self._accept_token(item, 2)]

    backend = Backend(
        ModelConfig(model_impl="native"), batch_size=2, queue_size=2, paged=True,
        prefill_chunk_size=128,
    )
    try:
        long = backend.submit(GenerationRequest("long", max_new_tokens=2), lambda: None)
        assert first_chunk.wait(5)
        short = backend.submit(GenerationRequest("short", max_new_tokens=2), lambda: None)
        resume.set()
        assert short.result(5).generated_tokens == 2
        assert long.result(5).generated_tokens == 2
        assert steps.index("short:decode") < max(
            i for i, step in enumerate(steps) if step == "long:prefill"
        )
        assert backend.prefill_stats["decode_steps_during_prefill"] == 1
    finally:
        resume.set()
        backend.close()

from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from inferix.cache.paged_cache import PagePool
from inferix.cache.prefix_cache import PrefixCache
from inferix.config import ModelConfig
from inferix.engine.batching import BatchedRuntime, Sequence
from inferix.engine.runtime import GenerationRequest


def test_retained_pages_survive_eviction_while_borrowed():
    torch = pytest.importorskip("torch")
    pool = PagePool(page_size=2, capacity=8)
    cache = PrefixCache(pool, capacity=2)
    layers = [SimpleNamespace(keys=torch.ones(1, 1, 5, 2), values=torch.ones(1, 1, 5, 2))]
    original = []
    pool.write(original, 0, layers, 0, 5)
    first, second = original[:2]
    cache.remember([10, 11, 20, 21, 30], original)
    pool.release(original)
    assert cache.acquire([10, 11]) == []
    borrowed = cache.acquire([10, 11, 20, 21, 31])
    assert borrowed == [first, second]

    sibling = cache.acquire([10, 11, 40, 41, 42])
    pool.write(sibling, 2, layers, 0, 3)
    cache.remember([10, 11, 40, 41, 42], sibling)
    assert cache.stats()["evictions"] == 1
    still_shared = cache.acquire([10, 11, 20, 21, 32])
    assert still_shared == [first]
    new = []
    pool.write(new, 0, layers, 0, 1)
    assert new[0] != second
    for pages in (borrowed, sibling, still_shared, new):
        pool.release(pages)
    assert pool.stats()["live_pages"] == 2
    cache.close()
    assert pool.stats()["live_pages"] == 0


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_cached_native_prefill_only_runs_suffix_and_preserves_output(device):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal unavailable")
    from inferix.backends.native_qwen3 import NativeQwen3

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
            prefix_cache_pages=capacity,
        )
        for capacity in (0, 4)
    ]
    shared = [1, 2, 3, 4] * 8
    requests = [GenerationRequest(str(i), max_new_tokens=3, temperature=0) for i in (1, 2)]
    for runtime in runtimes:
        runtime._model = model
        runtime._device = device
        runtime._tokenizer = SimpleNamespace(decode=lambda ids, **_: str(ids))
        runtime._encode = lambda r: {
            "input_ids": torch.tensor([shared + [int(r.prompt), 5, 6]], device=device)
        }
    lengths = []
    hook = model.register_forward_pre_hook(
        lambda _, __, kwargs: lengths.append(kwargs["input_ids"].shape[-1]), with_kwargs=True
    )
    try:
        with torch.inference_mode():
            modes = []
            for runtime in runtimes:
                replies = []
                for request in requests:
                    seq = Sequence(request, Future(), lambda: None)
                    assert runtime._prefill(seq)
                    active = [seq]
                    while active:
                        active = runtime._decode(active)
                    replies.append(seq.future.result())
                modes.append(replies)
        assert lengths == [35, 1, 1, 35, 1, 1, 35, 1, 1, 3, 1, 1]
        assert [result.text for result in modes[0]] == [result.text for result in modes[1]]
        assert [result.cached_prompt_tokens for result in modes[1]] == [0, 32]
    finally:
        hook.remove()
        for runtime in runtimes:
            runtime.close()

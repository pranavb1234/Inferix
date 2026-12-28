from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from inferix.config import ModelConfig
from inferix.engine.batching import BatchedRuntime, Sequence
from inferix.engine.runtime import GenerationRequest


@pytest.mark.parametrize(
    ("mode", "device"), [("dense", "cpu"), ("paged", "cpu"), ("indexed", "cpu"), ("indexed", "mps")]
)
def test_mixed_length_decode_matches_independent_qwen_forwards(mode: str, device: str) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Metal is unavailable")
    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        eos_token_id=None,
    )
    torch.manual_seed(12)
    model = transformers.Qwen3ForCausalLM(config).to(device).eval()
    runtime = BatchedRuntime(
        ModelConfig(device=device), batch_size=2, queue_size=2,
        paged=mode != "dense", indexed_gather=mode == "indexed",
    )
    runtime._model = model
    runtime._device = device

    def encode(request):
        ids = [[int(word) for word in request.prompt.split()]]
        return {"input_ids": torch.tensor(ids, device=device)}

    runtime._encode = encode
    runtime._tokenizer = SimpleNamespace(decode=lambda ids, **_: tuple(ids))
    requests = [
        GenerationRequest("4 5 " * 8, max_new_tokens=4, temperature=0),
        GenerationRequest("2 3 8 9 10 " * 4, max_new_tokens=5, temperature=0),
    ]
    sequences = [Sequence(request, Future(), lambda: None) for request in requests]
    try:
        with torch.inference_mode():
            assert all(runtime._prefill(sequence) for sequence in sequences)
            active = sequences
            while active:
                active = runtime._decode(active)
            for sequence in sequences:
                expected = model.generate(
                    **encode(sequence.request),
                    max_new_tokens=sequence.request.max_new_tokens,
                    do_sample=False,
                )[0, sequence.prompt_tokens :].tolist()
                assert sequence.future.result().text == tuple(expected)
            if runtime.page_pool is not None:
                stats = runtime.page_pool.stats()
                assert stats["live_pages"] == 0
                assert stats["reserved_pages"] == stats["peak_live_pages"] == 4
                reused = Sequence(requests[1], Future(), lambda: None)
                assert runtime._prefill(reused)
                assert runtime.page_pool.stats()["reserved_pages"] == 4
                while runtime._decode([reused]):
                    pass
                assert reused.future.result() == sequences[1].future.result()
                assert runtime.page_pool.stats()["live_pages"] == 0
    finally:
        runtime.close()

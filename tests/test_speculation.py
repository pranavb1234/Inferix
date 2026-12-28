from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from inferix.config import ModelConfig
from inferix.engine.batching import BatchedRuntime, Sequence
from inferix.engine.runtime import GenerationRequest
from inferix.engine.speculation import lookup_draft, verified_tokens


def test_lookup_and_greedy_verification():
    draft = lookup_draft([5, 6, 7, 8, 5, 6], 2)
    assert draft == [7, 8]
    assert verified_tokens(draft, [7, 8, 9]) == ([7, 8, 9], 2)
    assert verified_tokens(draft, [7, 3, 9]) == ([7, 3], 1)
    assert lookup_draft([1, 2, 3], 4) == []


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_speculative_cache_keeps_accepted_tokens_and_discards_rejected_tokens(device, monkeypatch):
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
    torch.manual_seed(17)
    model = transformers.Qwen3ForCausalLM(config).to(device).eval()
    runtime = BatchedRuntime(
        ModelConfig(device=device), batch_size=2, queue_size=2, paged=True, speculate=3
    )
    runtime._model = model
    runtime._device = device
    runtime._tokenizer = SimpleNamespace(decode=lambda ids, **_: tuple(ids))
    prompts = {"long": [2] * 14, "short": [5, 6, 7]}
    runtime._encode = lambda request: {
        "input_ids": torch.tensor([prompts[request.prompt]], device=device)
    }
    requests = [GenerationRequest(prompt, max_new_tokens=8, temperature=0) for prompt in prompts]
    try:
        with torch.inference_mode():
            expected = {
                prompt[0]: model.generate(
                    **runtime._encode(request), max_new_tokens=8, do_sample=False
                )[0, len(prompt) :].tolist()
                for request, prompt in zip(requests, prompts.values())
            }
            drafts = {
                2: expected[2][1:4],
                5: [(expected[5][1] + 1) % config.vocab_size, 1, 2],
            }
            monkeypatch.setattr(
                "inferix.engine.batching.lookup_draft",
                lambda history, limit: drafts.pop(history[0], []),
            )
            sequences = [Sequence(request, Future(), lambda: None) for request in requests]
            assert all(runtime._prefill(sequence) for sequence in sequences)
            active = sequences
            while active:
                active = runtime._decode(active)
            for sequence, prompt in zip(sequences, prompts.values()):
                assert sequence.future.result().text == tuple(expected[prompt[0]])
            assert runtime.speculation_stats == {
                "verification_steps": 1, "proposed_tokens": 6, "accepted_tokens": 3
            }
            assert runtime.page_pool.stats()["live_pages"] == 0
    finally:
        runtime.close()

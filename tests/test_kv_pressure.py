from threading import Event
from types import SimpleNamespace

import pytest

from inferix.config import ModelConfig
from inferix.engine.batching import BatchedRuntime
from inferix.engine.runtime import GenerationRequest


@pytest.mark.parametrize("cancel_paused", [False, True])
@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_pressure_requeues_started_request_without_repeating_output(cancel_paused, device):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "mps" and (
        not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader")
    ):
        pytest.skip("Metal shader compilation unavailable")
    from inferix.backends.native_qwen3 import NativeQwen3

    cfg = transformers.Qwen3Config(
        vocab_size=48, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1,
        head_dim=128 if device == "mps" else 8, eos_token_id=None,
    )
    torch.manual_seed(7)
    dtype = torch.float16 if device == "mps" else torch.float32
    model = NativeQwen3(cfg).to(device=device, dtype=dtype).eval()
    model.generation_config = transformers.GenerationConfig.from_model_config(cfg)
    observed = []
    ready = Event()
    cancel = Event()
    ids = torch.arange(1, 21, device=device)[None, :]

    class Backend(BatchedRuntime):
        def _fit_kv_step(self, active, prefilling, paused):
            super()._fit_kv_step(active, prefilling, paused)
            if paused and not observed:
                observed.append(len(paused[0].tokens))
                if cancel_paused:
                    cancel.set()

    def generate(budget):
        runtime = Backend(ModelConfig(model_impl="native", device=device), 2, 2, paged=True,
                          kv_capacity_pages=budget, direct_attention=None)
        runtime._model = model
        runtime._device = device
        runtime._inference_context = torch.inference_mode
        runtime._tokenizer = SimpleNamespace(
            decode=lambda tokens, **_: "".join(f"{token} " for token in tokens),
        )
        runtime._encode = lambda _: {"input_ids": ids}
        ready.clear()
        calls = []
        text = []
        try:
            requests = [GenerationRequest(str(i), max_new_tokens=28, temperature=0)
                        for i in range(2)]

            def start_first():
                calls.append(0)
                assert ready.wait(5)

            first = runtime.submit(requests[0], start_first)
            second = runtime.submit(
                requests[1], lambda: calls.append(1), cancel_event=cancel, on_text=text.append,
            )
            ready.set()
            results = [first.result(10), second.result(10)]
            assert calls == [0, 1]
            assert runtime.page_pool.stats()["live_pages"] == 0
            return results, "".join(text), runtime.kv_pressure_stats.copy()
        finally:
            ready.set()
            runtime.close()

    baseline, baseline_text, _ = generate(0)
    pressured, pressured_text, stats = generate(5)
    assert observed and 0 < observed[0] < 28
    assert pressured[0] == baseline[0]
    assert stats["preemptions"] == 1
    assert stats["reclaimed_pages"] > 0
    assert stats["paused"] == 0
    if cancel_paused:
        assert pressured[1].finish_reason == "cancelled"
        assert pressured[1].generated_tokens == observed[0]
        assert baseline_text.startswith(pressured_text)
        assert stats["cancelled_while_paused"] == 1
        assert stats["resumes"] == 0
    else:
        assert pressured == baseline
        assert pressured_text == baseline_text
        assert stats["resumes"] == 1
        assert stats["rebuilt_tokens"] >= ids.shape[-1]

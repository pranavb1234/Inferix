import pytest

from inferix.backends.cuda_decode import CudaDecode, DecodeBuffers


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fixed_decode_inputs_match_eager_across_different_requests(device: str) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA Graph replay requires an NVIDIA GPU")

    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
    )
    model = transformers.Qwen3ForCausalLM(config).to(device).eval()
    buffers = None
    decoder = CudaDecode(batch_size=2, width=16)
    with torch.inference_mode():
        for total, short in [(7, 3), (4, 2), (9, 6)]:
            prompt = torch.randint(0, config.vocab_size, (2, total), device=device)
            columns = torch.arange(total + 1, device=device)
            positions = torch.tensor([[total], [short]], device=device)
            mask = (columns >= total - positions).long()
            prompt_positions = (mask[:, :-1].cumsum(-1) - 1).clamp_min(0)
            prefill = model(
                input_ids=prompt,
                attention_mask=mask[:, :-1],
                position_ids=prompt_positions,
                use_cache=True,
            )
            cache = transformers.DynamicCache()
            for index, layer in enumerate(prefill.past_key_values.layers):
                cache.update(layer.keys, layer.values, index)
            tokens = torch.randint(0, config.vocab_size, (2, 1), device=device)
            eager = model(
                input_ids=tokens,
                attention_mask=mask,
                position_ids=positions,
                past_key_values=prefill.past_key_values,
                use_cache=True,
            )
            if device == "cuda":
                actual = decoder.run(model, tokens, positions, cache)
                assert actual is not None, decoder.stats()
            else:
                if buffers is None:
                    buffers = DecodeBuffers(cache, width=16)
                buffers.stage(tokens, positions, cache)
                actual = buffers.forward(model)
            torch.testing.assert_close(actual.logits, eager.logits, atol=1e-5, rtol=1e-4)
            for output, reference in zip(
                actual.past_key_values.layers, eager.past_key_values.layers
            ):
                for row, length in enumerate((total, short)):
                    torch.testing.assert_close(
                        output.keys[row, :, -length - 1 :], reference.keys[row, :, -length - 1 :]
                    )
                    torch.testing.assert_close(
                        output.values[row, :, -length - 1 :],
                        reference.values[row, :, -length - 1 :],
                    )
    if device == "cuda":
        assert decoder.stats()["replays"] == 3

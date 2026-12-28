import pytest


def test_native_qwen3_loads_sharded_weights_and_matches_cached_logits(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from inferix.backends.native_qwen3 import load_native_qwen3

    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        tie_word_embeddings=True,
    )
    torch.manual_seed(5)
    reference = transformers.Qwen3ForCausalLM(config).eval()
    reference.save_pretrained(tmp_path, max_shard_size="4KB")
    assert (tmp_path / "model.safetensors.index.json").is_file()
    native = load_native_qwen3(str(tmp_path), device="cpu", dtype=torch.float32)
    assert native.lm_head.weight is native.model.embed_tokens.weight

    ids = torch.tensor([[6, 4, 8, 9], [0, 0, 3, 7]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 0, 1, 1]])
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.inference_mode():
        reference_out = reference(input_ids=ids, attention_mask=mask, position_ids=positions)
        native_out = native(input_ids=ids, attention_mask=mask, position_ids=positions)
        torch.testing.assert_close(
            native_out.logits[mask.bool()], reference_out.logits[mask.bool()]
        )

        decode = torch.tensor([[2, 5], [4, 9]])
        columns = torch.arange(6)
        causal = columns <= torch.tensor([[4], [5]])
        keys = torch.cat((mask, torch.ones_like(decode)), dim=1)
        valid = causal[None, None, :, :] & keys[:, None, None, :].bool()
        args = {
            "input_ids": decode,
            "attention_mask": valid,
            "position_ids": mask.sum(dim=1, keepdim=True) + torch.arange(2),
        }
        want = reference(**args, past_key_values=reference_out.past_key_values).logits
        got = native(**args, past_key_values=native_out.past_key_values).logits
        torch.testing.assert_close(got, want)

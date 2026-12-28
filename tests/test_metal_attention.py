from types import SimpleNamespace

import pytest

from inferix.cache.paged_cache import MetalPagePool


def test_metal_attention_matches_dense_with_unequal_fragmented_pages():
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("Metal shader compilation unavailable")

    from torch.nn import functional as F

    rng = torch.Generator().manual_seed(7)

    def random(*shape):
        return torch.randn(shape, generator=rng).to(device="mps", dtype=torch.float16)

    def layers(length):
        return [
            SimpleNamespace(keys=random(1, 2, length, 128), values=random(1, 2, length, 128))
            for _ in range(2)
        ]

    pool = MetalPagePool(16, 16)
    lengths = [35, 16, 1]
    tables = [[], [], []]
    prompts = [layers(length) for length in lengths]
    # Interleave allocation so the first request's pages aren't consecutive.
    pool.write(tables[0], 0, prompts[0], 0, 16, source_end=16)
    pool.write(tables[1], 0, prompts[1], 0, 16)
    pool.write(tables[0], 16, prompts[0], 0, 19)
    pool.write(tables[2], 0, prompts[2], 0, 1)
    config = SimpleNamespace(num_attention_heads=4, num_key_value_heads=2)
    cache = pool.decode_cache(tables, lengths, config)
    assert cache.get_seq_length() == max(lengths)

    for layer in range(2):
        queries, keys, values = random(3, 4, 1, 128), random(3, 2, 1, 128), random(3, 2, 1, 128)
        actual = cache.attend(queries, keys, values, layer)
        for row, prompt in enumerate(prompts):
            dense_k = torch.cat((prompt[layer].keys, keys[row : row + 1]), dim=2)
            dense_v = torch.cat((prompt[layer].values, values[row : row + 1]), dim=2)
            expected = F.scaled_dot_product_attention(
                queries[row : row + 1],
                dense_k.repeat_interleave(2, dim=1),
                dense_v.repeat_interleave(2, dim=1),
            )
            torch.testing.assert_close(actual[row : row + 1], expected, atol=0.002, rtol=0.002)
        assert cache.layers[layer].keys is keys
        assert cache.layers[layer].values is values
